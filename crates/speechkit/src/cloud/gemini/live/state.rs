//! The Live transcription session state machine.
//!
//! The service sends, per speech segment, interim hypotheses while the
//! speaker talks and one finalized transcript when the segment ends. It
//! sends no speech activity and no timestamps, so this backend reports
//! neither: a segment starts where the previous one ended and ends at
//! the audio sent when its final transcript arrived. One utterance is
//! in flight at a time and segments arrive in order, so no reordering
//! is needed.

use std::time::Duration;

use crate::{
    SampleRate,
    asr::{AsrEvent, Partial, Segment, UtteranceId},
};

use super::protocol::Event;

/// Turns server events into ordered backend events.
#[derive(Debug)]
pub(crate) struct LiveState {
    /// The setup was confirmed.
    configured: bool,
    /// The end of the audio was sent; finals are still arriving.
    finishing: bool,
    /// The session is done: the connection may close without error.
    closed: bool,
    /// A final transcript arrived after the end of the audio was sent.
    final_at_finish: bool,
    /// A turn completed after the end of the audio was sent.
    turn_at_finish: bool,
    /// Audio frames sent on this connection, at 16 kHz.
    frames: u64,
    /// The audio sent on earlier connections of the same stream.
    offset: Duration,
    /// The next utterance ID.
    next: u64,
    /// The utterance in flight, if its interim text has started.
    utterance: Option<UtteranceId>,
    /// Its latest interim text.
    interim: String,
    /// Where the last segment ended.
    last_end: Duration,
    /// The service warned that this connection will close soon.
    go_away: bool,
}

impl LiveState {
    /// A session waiting for its setup to be confirmed.
    pub(crate) fn new() -> Self {
        Self {
            configured: false,
            finishing: false,
            closed: false,
            final_at_finish: false,
            turn_at_finish: false,
            frames: 0,
            offset: Duration::ZERO,
            next: 0,
            utterance: None,
            interim: String::new(),
            last_end: Duration::ZERO,
            go_away: false,
        }
    }

    /// The state for the next connection of the same stream: utterance
    /// IDs, segment times, and the audio sent go on from here.
    pub(crate) fn continued(&self) -> Self {
        let mut next = Self::new();
        next.offset = self.sent_time();
        next.next = self.next;
        next.last_end = self.last_end;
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

    /// Records audio sent.
    pub(crate) fn sent(&mut self, frames: usize) {
        self.frames += frames as u64;
    }

    fn sent_time(&self) -> Duration {
        self.offset + SampleRate::HZ_16000.duration_of(self.frames)
    }

    /// The end of the audio is being sent; finals may still arrive.
    pub(crate) fn begin_finish(&mut self) {
        self.finishing = true;
    }

    /// Marks the session done, after every final arrived.
    pub(crate) fn close(&mut self) {
        self.closed = true;
    }

    /// Whether every final arrived and nothing is pending.
    pub(crate) fn settled(&self) -> bool {
        self.finishing && self.utterance.is_none() && (self.final_at_finish || self.turn_at_finish)
    }

    /// The connection is being replaced: the speech in flight, if any,
    /// ends as a segment with its latest interim text, and the next
    /// connection carries the stream on as a new utterance.
    pub(crate) fn split(&mut self) -> Vec<AsrEvent> {
        match self.utterance.take() {
            Some(utterance) => {
                let text = std::mem::take(&mut self.interim);
                vec![self.segment(utterance, text)]
            }
            None => Vec::new(),
        }
    }

    fn segment(&mut self, utterance: UtteranceId, text: String) -> AsrEvent {
        let end = self.sent_time().max(self.last_end);
        let segment = Segment {
            utterance,
            text,
            start: self.last_end,
            end,
        };
        self.last_end = end;
        AsrEvent::Segment(segment)
    }

    /// Applies one server event.
    pub(crate) fn on_event(&mut self, event: Event) -> Vec<AsrEvent> {
        match event {
            Event::SetupComplete => {
                self.configured = true;
                Vec::new()
            }
            Event::GoAway => {
                self.go_away = true;
                Vec::new()
            }
            Event::Interim(text) => {
                if text.is_empty() {
                    return Vec::new();
                }
                let utterance = *self.utterance.get_or_insert_with(|| {
                    let id = UtteranceId(self.next);
                    self.next += 1;
                    id
                });
                self.interim.clone_from(&text);
                vec![AsrEvent::Partial(Partial { utterance, text })]
            }
            Event::Final(text) => {
                if self.finishing {
                    self.final_at_finish = true;
                }
                match self.utterance.take() {
                    Some(utterance) => {
                        self.interim.clear();
                        vec![self.segment(utterance, text)]
                    }
                    None if !text.is_empty() => {
                        let utterance = UtteranceId(self.next);
                        self.next += 1;
                        vec![self.segment(utterance, text)]
                    }
                    // A final with no speech and no words is the service
                    // settling a silence; it is no utterance.
                    None => Vec::new(),
                }
            }
            Event::TurnComplete => {
                if self.finishing {
                    self.turn_at_finish = true;
                    // The last speech ends with its interim text when no
                    // final came for it.
                    if let Some(utterance) = self.utterance.take() {
                        let text = std::mem::take(&mut self.interim);
                        return vec![self.segment(utterance, text)];
                    }
                }
                Vec::new()
            }
            // Errors fail the connection in the handler, not here.
            Event::Error(_) => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(events: &[AsrEvent]) -> Vec<String> {
        events
            .iter()
            .map(|event| match event {
                AsrEvent::Partial(p) => format!("p{}:{}", p.utterance.0, p.text),
                AsrEvent::Segment(s) => format!(
                    "s{}:{}@{}..{}",
                    s.utterance.0,
                    s.text,
                    s.start.as_millis(),
                    s.end.as_millis()
                ),
                other => format!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn interim_then_final_is_one_utterance() {
        let mut state = LiveState::new();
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
    fn a_final_without_interim_is_its_own_utterance() {
        let mut state = LiveState::new();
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
    fn finishing_settles_on_the_last_final_or_turn() {
        let mut state = LiveState::new();
        state.sent(16_000);
        state.on_event(Event::Interim("hel".into()));
        state.begin_finish();
        assert!(!state.settled());
        state.on_event(Event::TurnComplete);
        assert!(state.settled(), "the turn end finalizes the interim text");

        let mut silent = LiveState::new();
        silent.begin_finish();
        assert!(!silent.settled());
        silent.on_event(Event::TurnComplete);
        assert!(silent.settled(), "silence ends with its turn");

        let mut finalized = LiveState::new();
        finalized.begin_finish();
        finalized.on_event(Event::Final("hi".into()));
        assert!(finalized.settled());
    }

    #[test]
    fn a_split_ends_the_speech_in_flight() {
        let mut state = LiveState::new();
        state.sent(16_000);
        state.on_event(Event::Interim("half".into()));
        assert_eq!(texts(&state.split()), ["s0:half@0..1000"]);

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
        let mut state = LiveState::new();
        assert!(!state.go_away());
        state.on_event(Event::GoAway);
        assert!(state.go_away());
    }
}
