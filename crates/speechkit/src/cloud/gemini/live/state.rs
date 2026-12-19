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
    SampleRate,
    asr::{AsrEvent, KnownActivity, Partial, Segment, UtteranceId},
};

use super::protocol::Event;

/// Quiet after the last generation that settles a finishing session:
/// segments of a backlog arrive back to back, so a generation-complete
/// followed by this much silence means nothing more is coming.
const GENERATION_QUIET: Duration = Duration::from_millis(250);
/// Quiet with nothing in flight that settles a finishing session even
/// without a generation-complete: the service sends nothing for
/// silence, and nothing for speech it already finalized.
const SILENCE_QUIET: Duration = Duration::from_secs(1);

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
    /// A generation completed after the end of the audio was sent.
    generation_at_finish: bool,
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
    /// The service warned that this connection will close soon.
    go_away: bool,
}

impl LiveState {
    /// A session waiting for its setup to be confirmed, reporting
    /// service activity that may lag the audio sent by `lag`.
    pub(crate) fn new(lag: Duration) -> Self {
        Self {
            lag,
            configured: false,
            finishing: false,
            closed: false,
            generation_at_finish: false,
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
            go_away: false,
        }
    }

    /// The state for the next connection of the same stream, once this
    /// one settled: utterance IDs, activity, and times go on from here.
    pub(crate) fn continued(&self) -> Self {
        let mut next = Self::new(self.lag);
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

    /// Audio frames sent on this connection so far.
    pub(crate) fn frames(&self) -> u64 {
        self.frames
    }

    /// Records audio sent, and returns what that says about activity.
    pub(crate) fn sent(&mut self, frames: usize) -> Vec<AsrEvent> {
        self.frames += frames as u64;
        let mut out = Vec::new();
        self.report_activity(&mut out);
        out
    }

    fn sent_time(&self) -> Duration {
        self.offset + SampleRate::HZ_16000.duration_of(self.frames)
    }

    /// The end of the audio is being sent; finals may still arrive.
    /// The quiet intervals restart here, however long the service was
    /// silent before.
    pub(crate) fn begin_finish(&mut self) {
        self.finishing = true;
        self.generation_at_finish = false;
        self.finish_started = Instant::now();
    }

    /// Marks the session done, after everything settled.
    pub(crate) fn close(&mut self) {
        self.closed = true;
    }

    /// Whether nothing more can arrive: no utterance or speech in
    /// flight, and either a generation completed after the end of the
    /// audio followed by a quiet interval, or a longer quiet interval
    /// for a service that answers silence with nothing. A connection
    /// nothing was sent on settles at once.
    pub(crate) fn settled(&self, now: Instant) -> bool {
        if !self.finishing || self.utterance.is_some() || self.speaking.is_some() {
            return false;
        }
        if self.frames == 0 {
            return true;
        }
        let quiet = now.saturating_duration_since(self.last_event.max(self.finish_started));
        (self.generation_at_finish && quiet >= GENERATION_QUIET) || quiet >= SILENCE_QUIET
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
        self.last_committed = Some(utterance);
        AsrEvent::Segment(Segment {
            utterance,
            text,
            start,
            end,
        })
    }

    /// Applies one server event.
    pub(crate) fn on_event(&mut self, event: Event) -> Vec<AsrEvent> {
        self.last_event = Instant::now();
        let mut out = Vec::new();
        match event {
            Event::SetupComplete => {
                self.configured = true;
            }
            Event::GoAway => {
                self.go_away = true;
            }
            Event::ActivityStarted(at) => {
                let at = at + self.offset;
                if self.speaking.is_none() {
                    self.speaking = Some(at);
                    out.push(AsrEvent::SpeechStarted { at });
                }
            }
            Event::ActivityEnded(at) => {
                let at = at + self.offset;
                if let Some(start) = self.speaking.take() {
                    self.last_stop = self.last_stop.max(at);
                    match (self.utterance, self.last_committed) {
                        (Some(utterance), _) => {
                            self.ended_awaiting = Some(utterance);
                            out.push(AsrEvent::SpeechEnded { at, utterance });
                        }
                        (None, Some(utterance)) => {
                            self.last_committed = None;
                            out.push(AsrEvent::SpeechEnded { at, utterance });
                        }
                        (None, None) => {
                            // Speech with no transcript: an empty segment.
                            let utterance = self.fresh();
                            out.push(AsrEvent::SpeechEnded { at, utterance });
                            self.last_end = at.max(self.last_end);
                            out.push(AsrEvent::Segment(Segment {
                                utterance,
                                text: String::new(),
                                start,
                                end: at,
                            }));
                        }
                    }
                }
            }
            Event::Interim(text) => {
                if !text.is_empty() {
                    let utterance = self.open();
                    out.push(AsrEvent::Partial(Partial { utterance, text }));
                }
            }
            Event::Final(text) => match self.utterance.take() {
                Some(utterance) => {
                    if self.ended_awaiting == Some(utterance) {
                        self.ended_awaiting = None;
                    }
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
                if self.finishing {
                    self.generation_at_finish = true;
                }
                // Speech the service ended but sent no final transcript
                // for still closes its utterance, empty: interim text
                // is speculative and never promoted to a segment. This
                // is the one place confirmed words can be missing: the
                // service ended the speech and completed the
                // generation, just without a transcript.
                if let Some(utterance) = self.utterance.filter(|u| self.ended_awaiting == Some(*u))
                {
                    self.utterance = None;
                    self.ended_awaiting = None;
                    let start = self.current_start;
                    out.push(self.segment(utterance, String::new(), start));
                    self.last_committed = None;
                }
            }
            // A turn-complete carries no transcript in transcription
            // mode (the service was not observed to send one); the
            // per-segment generation-complete above is the completion
            // signal settling waits for. Errors fail the connection
            // in the handler, not here.
            Event::TurnComplete | Event::Error(_) => {}
        }
        self.report_activity(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> LiveState {
        LiveState::new(Duration::from_secs(1))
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
        assert_eq!(texts(&events), ["end@400:0", "s0:@100..400"]);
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
        assert_eq!(
            texts(&state.on_event(Event::GenerationComplete)),
            ["s0:@0..1000"]
        );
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
        assert!(state.settled(Instant::now() + Duration::from_millis(1_100)));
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
    fn finishing_settles_after_a_generation_and_quiet() {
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
        assert!(state.settled(soon), "generation plus quiet settles");
    }

    #[test]
    fn finishing_settles_on_quiet_for_silence() {
        let later = Instant::now() + Duration::from_secs(2);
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
