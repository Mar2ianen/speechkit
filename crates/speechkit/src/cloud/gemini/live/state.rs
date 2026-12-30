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

use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use crate::{
    SampleRate, SpeechError,
    asr::{AsrEvent, KnownActivity, Partial, Segment, UtteranceId},
};

use super::protocol::Event;

/// Default quiet interval after end-of-audio; a per-segment generation-complete
/// does not establish that the last submitted audio has been processed.
pub(crate) const FINISH_QUIET: Duration = Duration::from_secs(3);

// A server can report later VAD intervals before its previous transcript.
// Keep only timing and evidence of words for these intervals, not a second
// transcript buffer. Bound pathological streams that never give a final.
const MAX_DEFERRED_ACTIVITY: usize = 1024;

#[derive(Debug)]
struct DeferredSpeech {
    start: Duration,
    end: Option<Duration>,
    heard_interim: bool,
}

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
    /// Whether a nonempty hypothesis was observed for the head utterance.
    heard_interim: bool,
    /// Later VAD intervals, in observed order. Their events are emitted only
    /// after the earlier ID settles, preserving the public ID-order contract.
    deferred: VecDeque<DeferredSpeech>,
    /// A generation-complete may trail a final and must not settle a later ID.
    pending_generations: u64,
    /// A generation for the head may arrive before its final or VAD end.
    head_generation_seen: bool,
    /// Evidence of an empty completion is revocable by a later hypothesis;
    /// accounting for the generation itself is not.
    generation_allows_empty: bool,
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
            heard_interim: false,
            deferred: VecDeque::new(),
            pending_generations: 0,
            head_generation_seen: false,
            generation_allows_empty: false,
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

    /// Observed speech, including a later VAD interval whose events are
    /// deferred behind an earlier unsettled transcript.
    pub(crate) fn speaking(&self) -> bool {
        self.speaking.is_some() || self.deferred.back().is_some_and(|span| span.end.is_none())
    }

    fn quiescent(&self) -> bool {
        self.utterance.is_none()
            && self.speaking.is_none()
            && self.ended_awaiting.is_none()
            && self.deferred.is_empty()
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
        let deferred_empty = self
            .deferred
            .iter()
            .all(|span| span.end.is_some() && !span.heard_interim);
        if !self.finishing
            || self.speaking()
            || !(self.quiescent() || eligible_empty && deferred_empty)
        {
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
        self.heard_interim = false;
        self.head_generation_seen = false;
        self.generation_allows_empty = false;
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

    fn report_activity_before(&mut self, out: &mut Vec<AsrEvent>, hold: Option<Duration>) {
        let candidate = self
            .sent_time()
            .saturating_sub(self.lag)
            .max(self.last_stop);
        if let Some(through) = self.known.advance(candidate, hold) {
            out.push(AsrEvent::ActivityKnown { through });
        }
    }

    fn report_activity(&mut self, out: &mut Vec<AsrEvent>) {
        // Unpublished later activity must not be reported as known yet.
        let pending = self
            .speaking
            .into_iter()
            .chain(self.deferred.front().map(|span| span.start))
            .min();
        self.report_activity_before(out, pending);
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
        self.heard_interim = false;
        utterance
    }

    fn segment(&mut self, utterance: UtteranceId, text: String, start: Duration) -> AsrEvent {
        let end = self.sent_time().max(self.last_end).max(start);
        self.last_end = end;
        self.heard_interim = false;
        if !self.head_generation_seen {
            self.pending_generations = self.pending_generations.saturating_add(1);
        }
        self.head_generation_seen = false;
        self.generation_allows_empty = false;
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

    fn start_activity(&mut self, at: Duration, out: &mut Vec<AsrEvent>) {
        // Publish the known pause before the next start. Otherwise a later
        // promoted span would erase the endpoint detector's previous end
        // before it could observe a known-silent gap.
        self.report_activity_before(out, Some(at));
        self.last_committed = None;
        if self.utterance.is_none() {
            self.head_generation_seen = false;
            self.generation_allows_empty = false;
        } else {
            // A hypothesis can precede its delayed VAD start. Keep its ID
            // and generation accounting; prefer the observed start time.
            self.current_start = at;
        }
        self.speaking = Some(at);
        out.push(AsrEvent::SpeechStarted { at });
    }

    fn end_activity(&mut self, at: Duration, out: &mut Vec<AsrEvent>) {
        if let Some(start) = self.speaking.take() {
            self.last_stop = self.last_stop.max(at);
            let utterance = match (self.utterance, self.last_committed) {
                (Some(utterance), _) => {
                    self.ended_awaiting = Some(utterance);
                    self.empty_eligible = self.generation_allows_empty;
                    utterance
                }
                (None, Some(utterance)) => {
                    self.last_committed = None;
                    utterance
                }
                (None, None) => {
                    // Preserve the ID for a final without an interim.
                    let utterance = self.fresh();
                    self.utterance = Some(utterance);
                    self.current_start = start;
                    self.ended_awaiting = Some(utterance);
                    self.empty_eligible = true;
                    self.heard_interim = false;
                    utterance
                }
            };
            out.push(AsrEvent::SpeechEnded { at, utterance });
        }
    }

    /// Publish later activity in sequence once the preceding ID has settled.
    /// The wire has no transcript IDs. Do not output an ambiguous partial for
    /// a later interval while its predecessor is unresolved; final words are
    /// associated with the oldest unfinished interval in observed order.
    fn promote_deferred(&mut self, out: &mut Vec<AsrEvent>) {
        while self.utterance.is_none() && self.speaking.is_none() {
            let Some(span) = self.deferred.pop_front() else {
                break;
            };
            self.start_activity(span.start, out);
            if span.heard_interim {
                self.open();
                self.heard_interim = true;
            }
            if let Some(end) = span.end {
                self.end_activity(end, out);
                // A later observed start is already a boundary for a
                // wordless interval. Never manufacture final words.
                if !span.heard_interim && !self.deferred.is_empty() {
                    out.extend(self.close_empty());
                    continue;
                }
            }
            break;
        }
    }

    /// At the confirmed finishing quiet boundary, close all eligible empty
    /// intervals in ID order. A deferred interval with words cannot settle.
    pub(crate) fn close_eligible_empty(&mut self) -> Vec<AsrEvent> {
        let mut out = Vec::new();
        while let Some(empty) = self.close_empty() {
            out.push(empty);
            self.promote_deferred(&mut out);
        }
        self.report_activity(&mut out);
        out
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
                if !self.speaking() {
                    while self.ended_awaiting.is_some()
                        && self.empty_eligible
                        && (!self.heard_interim
                            || self.last_event.saturating_duration_since(previous_event)
                                >= self.finish_quiet)
                    {
                        out.extend(self.close_empty());
                        self.promote_deferred(&mut out);
                    }
                    if self.ended_awaiting.is_some() || !self.deferred.is_empty() {
                        if self.deferred.len() >= MAX_DEFERRED_ACTIVITY {
                            return Err(SpeechError::Capacity);
                        }
                        self.deferred.push_back(DeferredSpeech {
                            start: at,
                            end: None,
                            heard_interim: false,
                        });
                    } else {
                        self.start_activity(at, &mut out);
                    }
                }
            }
            Event::ActivityEnded(at) => {
                let Some(at) = at.checked_add(self.offset) else {
                    return Ok(out);
                };
                if let Some(span) = self.deferred.back_mut() {
                    if span.end.is_none() {
                        span.end = Some(at);
                    }
                } else {
                    self.end_activity(at, &mut out);
                }
            }
            Event::Interim(text) => {
                if !text.is_empty() {
                    // A late hypothesis disproves the no-hypothesis/settled
                    // generation observation; only a later final or generation
                    // can resolve it. Never silently commit empty instead.
                    // A late hypothesis revokes permission to close empty,
                    // not the fact that its generation was already observed.
                    self.empty_eligible = false;
                    self.generation_allows_empty = false;
                    if let Some(later) = self.deferred.back_mut() {
                        // The hypothesis may be a late event for the head or
                        // belong to the next speech. Preserve evidence of
                        // words but do not assign ambiguous partial text.
                        later.heard_interim = true;
                    } else {
                        let utterance = self.open();
                        self.heard_interim = true;
                        out.push(AsrEvent::Partial(Partial { utterance, text }));
                    }
                }
            }
            Event::Final(text) => {
                match self.utterance.take() {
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
                }
                self.promote_deferred(&mut out);
            }
            Event::GenerationComplete => {
                // A generation complete is not a session ACK; a delayed final
                // can still arrive. Defer empty until the next activity or
                // the finishing quiet boundary.
                if self.pending_generations > 0 {
                    self.pending_generations -= 1;
                } else if self.utterance.is_some() || self.speaking.is_some() {
                    self.head_generation_seen = true;
                    self.generation_allows_empty = true;
                    if self.utterance.is_some() && self.utterance == self.ended_awaiting {
                        self.empty_eligible = true;
                    }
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
    fn overlapping_speech_waits_for_the_earlier_final_in_id_order() {
        let mut state = state();
        state.sent(32_000);
        assert_eq!(
            texts(&state.on_event(Event::ActivityStarted(Duration::ZERO))),
            ["start@0"]
        );
        assert_eq!(texts(&state.on_event(Event::Interim("A".into()))), ["p0:A"]);
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(500)))),
            ["end@500:0"]
        );
        assert!(
            texts(&state.on_event(Event::ActivityStarted(Duration::from_millis(1000)))).is_empty()
        );
        assert!(state.speaking());
        assert!(texts(&state.on_event(Event::Interim("ambiguous".into()))).is_empty());
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(1500)))),
            Vec::<String>::new()
        );
        assert_eq!(
            texts(&state.on_event(Event::Final("First.".into()))),
            ["s0:First.@0..2000", "start@1000", "end@1500:1"]
        );
        // A trailing generation-complete for A cannot close B empty.
        assert!(texts(&state.on_event(Event::GenerationComplete)).is_empty());
        assert!(state.close_empty().is_none());
        assert_eq!(
            texts(&state.on_event(Event::Final("Second.".into()))),
            ["s1:Second.@1000..2000"]
        );
        state.begin_finish();
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn generation_before_final_does_not_consume_the_next_generations_only_signal() {
        let mut state = state();
        state.sent(32_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("A".into()));
        state.on_event(Event::ActivityEnded(Duration::from_millis(500)));
        state.on_event(Event::GenerationComplete);
        state.on_event(Event::ActivityStarted(Duration::from_millis(1000)));
        state.on_event(Event::Interim("B".into()));
        state.on_event(Event::ActivityEnded(Duration::from_millis(1500)));
        assert_eq!(
            texts(&state.on_event(Event::Final("First.".into()))),
            ["s0:First.@0..2000", "start@1000", "end@1500:1"]
        );
        state.on_event(Event::GenerationComplete);
        state.begin_finish();
        assert!(state.settled(Instant::now() + FINISH_QUIET));
        assert_eq!(texts(&state.close_eligible_empty()), ["s1:@1000..2000"]);
    }

    #[test]
    fn late_interim_revokes_empty_permission_without_recreating_generation_debt() {
        let mut state = state();
        state.sent(32_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("A".into()));
        state.on_event(Event::ActivityEnded(Duration::from_millis(500)));
        state.on_event(Event::GenerationComplete);
        assert_eq!(
            texts(&state.on_event(Event::Interim("late A".into()))),
            ["p0:late A"]
        );
        assert!(state.close_empty().is_none());
        state.on_event(Event::ActivityStarted(Duration::from_millis(1000)));
        state.on_event(Event::Interim("B".into()));
        state.on_event(Event::ActivityEnded(Duration::from_millis(1500)));
        state.on_event(Event::Final("First.".into()));
        assert_eq!(state.pending_generations, 0);
        state.on_event(Event::GenerationComplete);
        state.begin_finish();
        assert!(state.settled(Instant::now() + FINISH_QUIET));
        assert_eq!(texts(&state.close_eligible_empty()), ["s1:@1000..2000"]);
    }

    #[test]
    fn delayed_vad_start_retains_the_existing_head_generation() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::Interim("words".into()));
        state.on_event(Event::GenerationComplete);
        state.on_event(Event::ActivityStarted(Duration::from_millis(100)));
        assert_eq!(
            texts(&state.on_event(Event::Final("Words.".into()))),
            ["s0:Words.@100..1000"]
        );
        assert_eq!(state.pending_generations, 0);
    }

    #[test]
    fn generation_before_vad_end_is_remembered_without_promoting_interim_words() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("speculative".into()));
        state.on_event(Event::GenerationComplete);
        state.on_event(Event::ActivityEnded(Duration::from_millis(800)));
        state.begin_finish();
        assert!(state.settled(Instant::now() + FINISH_QUIET));
        assert_eq!(texts(&state.close_eligible_empty()), ["s0:@0..800"]);
    }

    #[test]
    fn wordless_cough_closes_on_next_start_without_waiting_for_quiet() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::from_millis(100)));
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(200)))),
            ["end@200:0"]
        );
        assert_eq!(
            texts(&state.on_event(Event::ActivityStarted(Duration::from_millis(300)))),
            ["s0:@100..200", "start@300"]
        );
        assert_eq!(
            texts(&state.on_event(Event::Interim("Hello".into()))),
            ["p1:Hello"]
        );
        assert_eq!(
            texts(&state.on_event(Event::ActivityEnded(Duration::from_millis(800)))),
            ["end@800:1"]
        );
        assert_eq!(
            texts(&state.on_event(Event::Final("Hello.".into()))),
            ["s1:Hello.@300..1000"]
        );
    }

    #[test]
    fn several_deferred_intervals_publish_in_order_and_hold_back_activity() {
        let mut state = state();
        state.sent(16_000);
        state.on_event(Event::ActivityStarted(Duration::ZERO));
        state.on_event(Event::Interim("first".into()));
        state.on_event(Event::ActivityEnded(Duration::from_millis(100)));
        state.on_event(Event::ActivityStarted(Duration::from_millis(200)));
        state.on_event(Event::ActivityEnded(Duration::from_millis(300)));
        state.on_event(Event::ActivityStarted(Duration::from_millis(400)));
        assert!(state.sent(32_000).iter().all(|e| !matches!(e, AsrEvent::ActivityKnown { through } if *through > Duration::from_millis(200))));
        let events = state.on_event(Event::Final("First.".into()));
        let end = events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    AsrEvent::SpeechEnded {
                        utterance: UtteranceId(1),
                        ..
                    }
                )
            })
            .unwrap();
        let next = events.iter().position(|event| matches!(event, AsrEvent::SpeechStarted { at } if *at == Duration::from_millis(400))).unwrap();
        assert!(events[end + 1..next].iter().any(|event| matches!(event, AsrEvent::ActivityKnown { through } if *through == Duration::from_millis(400))));
        assert_eq!(
            texts(&events),
            [
                "s0:First.@0..3000",
                "start@200",
                "end@300:1",
                "s1:@200..3000",
                "start@400"
            ]
        );
        assert_eq!(
            texts(&state.on_event(Event::Interim("third".into()))),
            ["p2:third"]
        );
        state.on_event(Event::ActivityEnded(Duration::from_millis(500)));
        assert_eq!(
            texts(&state.on_event(Event::Final("Third.".into()))),
            ["s2:Third.@400..3000"]
        );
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
