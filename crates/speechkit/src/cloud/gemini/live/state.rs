//! The Live transcription session state machine.
//!
//! The service sends, per speech segment, interim hypotheses while the
//! speaker talks and one finalized transcript when the segment ends,
//! followed by a generation-complete. Speech activity arrives as
//! `voiceActivity` start and end events with audio offsets. A segment
//! starts at its activity start (or where the previous segment ended)
//! and ends at the audio sent when its final arrived.
//!
//! There is no session-level end signal: a generation-complete is
//! per segment, and the service answers an end-of-audio on silence
//! with nothing at all. Settling after the end of the audio therefore
//! also needs a quiet interval with nothing in flight, which
//! [`settled`](LiveState::settled) spells out.

use std::time::{Duration, Instant};

use crate::{
    SampleRate, SpeechError,
    asr::{AsrEvent, KnownActivity, Partial, Segment, UtteranceId},
};

use super::protocol::{BACKEND, Event};

/// Default quiet interval after end-of-audio; a per-segment generation-complete
/// does not establish that the last submitted audio has been processed.
pub(crate) const FINISH_QUIET: Duration = Duration::from_secs(3);

/// Turns server events into ordered backend events.
#[derive(Debug)]
pub(crate) struct LiveState {
    lag: Duration,
    /// The setup was confirmed.
    configured: bool,
    /// The end of the audio was sent; finals may still arrive.
    finishing: bool,
    /// The session is done: the connection may close without error.
    closed: bool,
    /// Minimum quiet after end-of-audio, regardless of earlier generations.
    finish_quiet: Duration,
    /// A connection may be closed by the service after this much input inactivity.
    idle_limit: Duration,
    last_audio: Instant,
    /// When the end of the audio was sent, for the quiet intervals
    /// above: quiet before finishing does not count toward settling.
    finish_started: Instant,
    /// The last server event, for the quiet intervals above.
    last_event: Instant,
    /// Audio frames sent on this connection, at 16 kHz.
    frames: u64,
    /// The audio sent on earlier connections of the same stream.
    offset: Duration,
    /// The next utterance ID.
    next: u64,
    /// The utterance in flight, once an interim hypothesis started it.
    utterance: Option<UtteranceId>,
    /// Where the utterance in flight started.
    current_start: Duration,
    /// Where the last segment ended.
    last_end: Duration,
    /// Where the speech in progress started, as the service reported.
    speaking: Option<Duration>,
    /// Where the last speech ended, as the service reported.
    last_stop: Duration,
    /// How far activity is known.
    known: KnownActivity,
    /// The last committed utterance no `SpeechEnded` has named yet.
    last_committed: Option<UtteranceId>,
    /// An utterance whose speech ended but whose segment may still come.
    ended_awaiting: Option<UtteranceId>,
    /// A speech interval with no final yet may close empty after confirmed
    /// generation completion (or when no hypothesis was ever received).
    empty_eligible: bool,
    /// The service warned that this connection will close soon.
    go_away: bool,
}

impl LiveState {
    /// A session waiting for its setup to be confirmed, reporting
    /// service activity that may lag the audio sent by `lag`.
    pub(crate) fn new(lag: Duration, finish_quiet: Duration, idle_limit: Duration) -> Self {
        Self {
            lag,
            configured: false,
            finishing: false,
            closed: false,
            finish_quiet,
            idle_limit,
            last_audio: Instant::now(),
            finish_started: Instant::now(),
            last_event: Instant::now(),
            frames: 0,
            offset: Duration::ZERO,
            next: 0,
            utterance: None,
            current_start: Duration::ZERO,
            last_end: Duration::ZERO,
            speaking: None,
            last_stop: Duration::ZERO,
            known: KnownActivity::default(),
            last_committed: None,
            ended_awaiting: None,
            empty_eligible: false,
            go_away: false,
        }
    }

    /// The state for the next connection of the same stream, once this
    /// one settled: utterance IDs, activity, and times go on from here.
    pub(crate) fn continued(&self) -> Self {
        let mut next = Self::new(self.lag, self.finish_quiet, self.idle_limit);
        next.offset = self.sent_time();
        next.next = self.next;
        next.last_end = self.last_end;
        next.current_start = self.last_end;
        next.speaking = self.speaking;
        next.last_stop = self.last_stop;
        next.known = self.known;
        next
    }

    /// Whether the setup was confirmed.
    pub(crate) fn configured(&self) -> bool {
        self.configured
    }

    /// Whether the service warned that this connection will close soon.
    pub(crate) fn go_away(&self) -> bool {
        self.go_away
    }

    /// Whether the connection may end without error.
    pub(crate) fn may_close(&self) -> bool {
        self.closed
    }

    /// Only known idle peer-close codes may be recovered, and never during
    /// an active finish or with unresolved speech.
    pub(crate) fn accepts_idle_close(&self, code: Option<u16>) -> bool {
        self.configured
            && !self.finishing
            && self.idle_due(Instant::now())
            && self.quiescent()
            && matches!(code, Some(1000 | 1001 | 1008))
    }

    /// Rotate before the advertised idle limit, or resume a cleanly ended
    /// idle connection. Unsettled speech is never classified as a clean close.
    pub(crate) fn idle_due(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.last_audio) >= self.idle_limit / 10 * 9
    }

    fn quiescent(&self) -> bool {
        self.utterance.is_none() && self.speaking.is_none() && self.ended_awaiting.is_none()
    }

    /// Audio frames sent on this connection so far.
    pub(crate) fn frames(&self) -> u64 {
        self.frames
    }

    /// Records audio sent, and returns what that says about activity.
    pub(crate) fn sent(&mut self, frames: usize) -> Vec<AsrEvent> {
        self.frames = self.frames.saturating_add(frames as u64);
        self.last_audio = Instant::now();
        let mut out = Vec::new();
        self.report_activity(&mut out);
        out
    }

    fn sent_time(&self) -> Duration {
        self.offset
            .saturating_add(SampleRate::HZ_16000.duration_of(self.frames))
    }

    /// The end of the audio is being sent; finals may still arrive.
    /// The quiet intervals restart here, however long the service was
    /// silent before.
    pub(crate) fn begin_finish(&mut self) {
        self.finishing = true;
        self.finish_started = Instant::now();
    }

    /// End-of-audio has now actually been sent. Earlier quiet does not count.
    pub(crate) fn end_sent(&mut self) {
        self.finish_started = Instant::now();
    }

    /// Marks the session done, after everything settled.
    pub(crate) fn close(&mut self) {
        self.closed = true;
    }

    /// Heuristic completion for the service, which has no session-level final
    /// acknowledgement and sends nothing for silence. Do not shorten the wait
    /// after a segment completes; it says nothing about later audio.
    pub(crate) fn settled(&self, now: Instant) -> bool {
        let eligible_empty = self.empty_eligible
            && self.utterance.is_some()
            && self.utterance == self.ended_awaiting;
        if !self.finishing || self.speaking.is_some() || (!self.quiescent() && !eligible_empty) {
            return false;
        }
        if self.frames == 0 {
            return true;
        }
        now.saturating_duration_since(self.last_event.max(self.finish_started)) >= self.finish_quiet
    }

    /// Emit an ended interval with no confirmed transcript, only when its
    /// completion is eligible and the caller has reached a boundary.
    pub(crate) fn close_empty(&mut self) -> Option<AsrEvent> {
        let utterance = self
            .utterance
            .filter(|id| self.empty_eligible && self.ended_awaiting == Some(*id))?;
        self.utterance = None;
        self.ended_awaiting = None;
        self.empty_eligible = false;
        self.last_committed = None;
        let end = self.last_stop.max(self.current_start).max(self.last_end);
        self.last_end = end;
        Some(AsrEvent::Segment(Segment {
            utterance,
            text: String::new(),
            start: self.current_start,
            end,
        }))
    }

    fn report_activity(&mut self, out: &mut Vec<AsrEvent>) {
        let candidate = self
            .sent_time()
            .saturating_sub(self.lag)
            .max(self.last_stop);
        if let Some(through) = self.known.advance(candidate, self.speaking) {
            out.push(AsrEvent::ActivityKnown { through });
        }
    }

    fn fresh(&mut self) -> UtteranceId {
        let id = UtteranceId(self.next);
        self.next += 1;
        id
    }

    /// Opens the utterance in flight if there is none, at the speech
    /// start the service reported or where the last segment ended.
    fn open(&mut self) -> UtteranceId {
        if let Some(utterance) = self.utterance {
            return utterance;
        }
        let utterance = self.fresh();
        self.current_start = self.speaking.unwrap_or(self.last_end);
        self.utterance = Some(utterance);
        utterance
    }

    fn segment(&mut self, utterance: UtteranceId, text: String, start: Duration) -> AsrEvent {
        let end = self.sent_time().max(self.last_end).max(start);
        self.last_end = end;
        if self.ended_awaiting == Some(utterance) {
            self.ended_awaiting = None;
            self.empty_eligible = false;
            self.last_committed = None;
        } else if self.speaking.is_some() {
            // Only a final observed within the current activity can be named
            // by its later SpeechEnded event. A standalone final has no such
            // observed relationship.
            self.last_committed = Some(utterance);
        } else {
            self.last_committed = None;
        }
        AsrEvent::Segment(Segment {
            utterance,
            text,
            start,
            end,
        })
    }

    /// Applies one server event.
    pub(crate) fn try_on_event(&mut self, event: Event) -> Result<Vec<AsrEvent>, SpeechError> {
        let previous_event = self.last_event;
        self.last_event = Instant::now();
        let mut out = Vec::new();
        match event {
            Event::SetupComplete => {
                self.configured = true;
                self.last_audio = Instant::now();
            }
            Event::GoAway => {
                self.go_away = true;
            }
            Event::ActivityStarted(at) => {
                let Some(at) = at.checked_add(self.offset) else {
                    return Ok(out);
                };
                if self.speaking.is_none() {
                    // The protocol does not attach an utterance identity to
                    // a transcript. Do not assign new speech to the unresolved
                    // prior ID or guess which utterance an unlabelled final is for.
                    if self.ended_awaiting.is_some() {
                        if self.empty_eligible
                            && self.last_event.saturating_duration_since(previous_event)
                                >= self.finish_quiet
                        {
                            out.extend(self.close_empty());
                        } else {
                            return Err(SpeechError::backend(
                                BACKEND,
                                true,
                                "the service began new speech before settling the previous utterance",
                            ));
                        }
                    }
                    self.last_committed = None;
                    self.speaking = Some(at);
                    out.push(AsrEvent::SpeechStarted { at });
                }
            }
            Event::ActivityEnded(at) => {
                let Some(at) = at.checked_add(self.offset) else {
                    return Ok(out);
                };
                if let Some(start) = self.speaking.take() {
                    self.last_stop = self.last_stop.max(at);
                    match (self.utterance, self.last_committed) {
                        (Some(utterance), _) => {
                            self.ended_awaiting = Some(utterance);
                            self.empty_eligible = false;
                            out.push(AsrEvent::SpeechEnded { at, utterance });
                        }
                        (None, Some(utterance)) => {
                            self.last_committed = None;
                            out.push(AsrEvent::SpeechEnded { at, utterance });
                        }
                        (None, None) => {
                            // A final can arrive after the end even without an
                            // interim. Reserve the ID and do not emit empty yet.
                            let utterance = self.fresh();
                            self.utterance = Some(utterance);
                            self.current_start = start;
                            self.ended_awaiting = Some(utterance);
                            self.empty_eligible = true;
                            out.push(AsrEvent::SpeechEnded { at, utterance });
                        }
                    }
                }
            }
            Event::Interim(text) => {
                if !text.is_empty() {
                    // A late hypothesis disproves the no-hypothesis/settled
                    // generation observation; only a later final or generation
                    // can resolve it. Never silently commit empty instead.
                    self.empty_eligible = false;
                    let utterance = self.open();
                    out.push(AsrEvent::Partial(Partial { utterance, text }));
                }
            }
            Event::Final(text) => match self.utterance.take() {
                Some(utterance) => {
                    let start = self.current_start;
                    out.push(self.segment(utterance, text, start));
                }
                None if !text.is_empty() => {
                    let utterance = self.fresh();
                    let start = self.speaking.unwrap_or(self.last_end);
                    out.push(self.segment(utterance, text, start));
                }
                // A final with no speech and no words is the service
                // settling a silence; it is no utterance.
                None => {}
            },
            Event::GenerationComplete => {
                // A generation complete is not a session ACK; a delayed final
                // can still arrive. Defer empty until the next activity or
                // the finishing quiet boundary.
                if self.utterance.is_some() && self.utterance == self.ended_awaiting {
                    self.empty_eligible = true;
                }
            }
            // A turn-complete carries no transcript in transcription
            // mode (the service was not observed to send one); the
            // per-segment generation-complete above is not a session
            // completion signal. Errors fail the connection
            // in the handler, not here.
            Event::TurnComplete | Event::Error(_) => {}
        }
        self.report_activity(&mut out);
        Ok(out)
    }

    #[cfg(test)]
    fn on_event(&mut self, event: Event) -> Vec<AsrEvent> {
        self.try_on_event(event)
            .expect("ordinary unambiguous fixture event")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> LiveState {
        LiveState::new(
            Duration::from_secs(1),
            FINISH_QUIET,
            Duration::from_secs(120),
        )
    }

    fn texts(events: &[AsrEvent]) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                AsrEvent::Partial(p) => Some(format!("p{}:{}", p.utterance.0, p.text)),
                AsrEvent::Segment(s) => Some(format!(
                    "s{}:{}@{}..{}",
                    s.utterance.0,
                    s.text,
                    s.start.as_millis(),
                    s.end.as_millis()
                )),
                AsrEvent::SpeechStarted { at } => Some(format!("start@{}", at.as_millis())),
                AsrEvent::SpeechEnded { at, utterance } => {
                    Some(format!("end@{}:{}", at.as_millis(), utterance.0))
                }
                AsrEvent::ActivityKnown { .. } => None,
            })
            .collect()
    }

    #[test]
    fn interim_then_final_is_one_utterance() {
        let mut state = state();
        state.on_event(Event::SetupComplete);
        state.sent(16_000);
        assert_eq!(
            texts(&state.on_event(Event::Interim("hel".into()))),
            ["p0:hel"]
        );
        assert_eq!(
            texts(&state.on_event(Event::Interim("hello".into()))),
            ["p0:hello"]
        );
        state.sent(16_000);
        assert_eq!(
            texts(&state.on_event(Event::Final("Hello.".into()))),
            ["s0:Hello.@0..2000"]
        );
        // The next speech is the next utterance, starting where this ended.
        state.on_event(Event::Interim("bye".into()));
        assert_eq!(
            texts(&state.on_event(Event::Final("Bye.".into()))),
            ["s1:Bye.@2000..2000"]
        );
    }

    #[test]
    fn activity_starts_and_ends_around_committed_utterances() {
        let mut state = state();
        state.sent(16_000);
        assert_eq!(
            texts(&state.on_event(Event::ActivityStarted(Duration::from_millis(320)))),
            ["start@320"]
        );
        state.on_event(Event::Interim("hi".into()));
        state.sent(16_000);
        // The service sends the final and its generation-complete, then
        // the end of speech naming that utterance.
        state.on_event(Event::Final("Hi.".into()));
        state.on_event(Event::GenerationComplete);
        let events = state.on_event(Event::ActivityEnded(Duration::from_millis(1_900)));
        assert_eq!(texts(&events), ["end@1900:0"]);
    }

    #[test]
    fn an_end_before_the_final_names_the_pending_utterance() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("hel".into()));
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(900)))),
            ["end@900:0"]
        );
        assert_eq!(
            texts(&state.on_event(Event::Final("Hello.".into()))),
            ["s0:Hello.@0..1000"]
        );
    }

    #[test]
    fn speech_without_words_is_an_empty_segment() {
        let mut state = state();
        state.on_event(Event::ActivityStarted(Duration::from_millis(100)));
        let events = state.on_event(Event::ActivityEnded(Duration::from_millis(400)));
        assert_eq!(texts(&events), ["end@400:0"]);
        assert_eq!(texts(&[state.close_empty().unwrap()]), ["s0:@100..400"]);
    }

    #[test]
    fn generation_without_final_closes_ended_speech_empty() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("mumble".into()));
        state.on_event(Event::ActivityEnded(Duration::from_millis(800)));
        // The interim text is speculative: without a final transcript
        // the segment is empty, never the interim words.
        assert!(texts(&state.on_event(Event::GenerationComplete)).is_empty());
        assert_eq!(texts(&[state.close_empty().unwrap()]), ["s0:@0..800"]);
    }

    #[test]
    fn standalone_final_cannot_be_named_by_later_activity_end() {
        let mut state = state();
        state.sent(16_000);
        assert_eq!(
            texts(&state.on_event(Event::Final("Standalone.".into()))),
            ["s0:Standalone.@0..1000"]
        );
        state.sent(16_000);
        assert_eq!(
            texts(&state.on_event(Event::ActivityStarted(Duration::from_secs(1)))),
            ["start@1000"]
        );
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(1800)))),
            ["end@1800:1"]
        );
        assert_eq!(
            texts(&state.on_event(Event::Final("Later.".into()))),
            ["s1:Later.@1000..2000"]
        );
    }

    #[test]
    fn ended_before_final_never_names_that_utterance_again() {
        let mut state = state();
        state.sent(32_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("first".into()));
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(500)))),
            ["end@500:0"]
        );
        assert_eq!(
            texts(&state.on_event(Event::Final("First.".into()))),
            ["s0:First.@0..2000"]
        );
        state.on_event(Event::ActivityStarted(Duration::from_millis(1000)));
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(1500)))),
            ["end@1500:1"]
        );
        assert_eq!(
            texts(&state.on_event(Event::Final("Second.".into()))),
            ["s1:Second.@1000..2000"]
        );
    }

    #[test]
    fn no_interim_or_earlier_generation_does_not_preempt_a_late_final() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(800)))),
            ["end@800:0"]
        );
        assert!(texts(&state.on_event(Event::GenerationComplete)).is_empty());
        assert_eq!(
            texts(&state.on_event(Event::Final("Late.".into()))),
            ["s0:Late.@0..1000"]
        );
        assert!(state.close_empty().is_none());
    }

    #[test]
    fn overlapping_unresolved_speech_refuses_ambiguous_attribution() {
        let mut state = state();
        state.sent(32_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("A".into()));
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(500)))),
            ["end@500:0"]
        );
        let error = state
            .try_on_event(Event::ActivityStarted(Duration::from_millis(1000)))
            .unwrap_err();
        assert!(error.retryable());
        // B was not started or assigned A's ID; prior confirmed events remain.
        assert!(state.speaking.is_none());
        assert_eq!(state.ended_awaiting, Some(UtteranceId(0)));
    }

    #[test]
    fn a_late_interim_after_ended_silence_requires_new_confirmation() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::ActivityEnded(Duration::from_millis(800)));
        assert_eq!(
            texts(&state.on_event(Event::Interim("late".into()))),
            ["p0:late"]
        );
        state.begin_finish();
        state.end_sent();
        assert!(!state.settled(Instant::now() + FINISH_QUIET));
        assert!(state.close_empty().is_none());
        assert_eq!(
            texts(&state.on_event(Event::Final("Late.".into()))),
            ["s0:Late.@0..1000"]
        );
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn finishing_quiet_starts_when_end_signal_is_sent() {
        let mut state = state();
        state.sent(16_000);
        state.begin_finish();
        state.finish_started = Instant::now()
            .checked_sub(FINISH_QUIET)
            .expect("short quiet interval fits the monotonic clock");
        state.last_event = state.finish_started;
        state.end_sent();
        assert!(!state.settled(Instant::now()));
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn finishing_does_not_inherit_quiet_from_before_the_finish() {
        let mut state = state();
        state.on_event(Event::SetupComplete);
        state.sent(16_000);
        // No server event for two seconds, then audio and finish at
        // once: the pre-finish silence must not settle the session
        // before the service can answer the end of the audio.
        if let Some(earlier) = Instant::now().checked_sub(Duration::from_secs(2)) {
            state.last_event = earlier;
        }
        state.begin_finish();
        assert!(!state.settled(Instant::now()));
        assert!(!state.settled(Instant::now() + Duration::from_millis(1_100)));
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn a_final_without_interim_is_its_own_utterance() {
        let mut state = state();
        state.sent(8_000);
        assert_eq!(
            texts(&state.on_event(Event::Final("hi".into()))),
            ["s0:hi@0..500"]
        );
        // An empty final with nothing in flight makes no utterance.
        assert!(state.on_event(Event::Final(String::new())).is_empty());
        assert_eq!(
            texts(&state.on_event(Event::Final("next".into()))),
            ["s1:next@500..500"]
        );
    }

    #[test]
    fn a_generation_does_not_shorten_finishing_quiet() {
        let soon = Instant::now() + Duration::from_millis(600);
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("hel".into()));
        state.begin_finish();
        assert!(!state.settled(soon), "speech is still in flight");
        state.on_event(Event::Final("Hello.".into()));
        assert!(!state.settled(soon), "speech has not ended yet");
        state.on_event(Event::ActivityEnded(Duration::from_secs(1)));
        assert!(!state.settled(Instant::now()), "no quiet interval yet");
        state.on_event(Event::GenerationComplete);
        assert!(!state.settled(soon), "one generation is not end-of-stream");
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn finishing_settles_on_quiet_for_silence() {
        let later = Instant::now() + Duration::from_secs(4);
        let mut state = state();
        state.sent(16_000);
        state.begin_finish();
        assert!(!state.settled(Instant::now()));
        assert!(
            state.settled(later),
            "the service answers silence with nothing"
        );
    }

    #[test]
    fn a_connection_nothing_was_sent_on_settles_at_once() {
        let mut state = state();
        state.begin_finish();
        assert!(state.settled(Instant::now()));
    }

    #[test]
    fn a_continued_state_goes_on_from_the_last() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::Final("one".into()));
        state.on_event(Event::GenerationComplete);

        let mut next = state.continued();
        assert!(!next.configured());
        next.sent(16_000);
        next.on_event(Event::Interim("rest".into()));
        assert_eq!(
            texts(&next.on_event(Event::Final("rest.".into()))),
            ["s1:rest.@1000..2000"]
        );
    }

    #[test]
    fn go_away_is_remembered() {
        let mut state = state();
        assert!(!state.go_away());
        state.on_event(Event::GoAway);
        assert!(state.go_away());
    }
}
