//! Continuous Live transcription, not utterance/VAD alignment.
//! Input transcription and activity arrive independently, without a shared
//! correlation ID or guaranteed ordering. A client ID groups sequential
//! interim updates until the next final, never a service VAD interval.
//! Segment times approximate the audio submitted when finals arrive.
//! There is no session-level final ACK: finishing uses a quiet observation
//! interval, and unresolved nonempty interim text never becomes a segment.

use std::time::{Duration, Instant};

use crate::{
    SampleRate,
    asr::{AsrEvent, Partial, Segment, UtteranceId},
};

use super::protocol::Event;

pub(crate) const FINISH_QUIET: Duration = Duration::from_secs(3);

#[derive(Debug)]
pub(crate) struct LiveState {
    configured: bool,
    finishing: bool,
    closed: bool,
    finish_quiet: Duration,
    idle_limit: Duration,
    last_audio: Instant,
    finish_started: Instant,
    last_event: Instant,
    /// Frames submitted on the current connection.
    frames: u64,
    replacement: bool,
    nonzero_pcm_sent: bool,
    input_final_after_nonzero: bool,
    /// Audio submitted on previous connections of this stream.
    offset: Duration,
    next: u64,
    /// Client-side pending hypothesis ID; unrelated to VAD intervals.
    pending: Option<UtteranceId>,
    last_end: Duration,
    /// Advisory VAD start, only for pause/idle rotation, never emitted.
    speaking: Option<Duration>,
    go_away: bool,
}

impl LiveState {
    pub(crate) fn new(finish_quiet: Duration, idle_limit: Duration) -> Self {
        Self {
            configured: false,
            finishing: false,
            closed: false,
            finish_quiet,
            idle_limit,
            last_audio: Instant::now(),
            finish_started: Instant::now(),
            last_event: Instant::now(),
            frames: 0,
            replacement: false,
            nonzero_pcm_sent: false,
            input_final_after_nonzero: false,
            offset: Duration::ZERO,
            next: 0,
            pending: None,
            last_end: Duration::ZERO,
            speaking: None,
            go_away: false,
        }
    }

    /// The caller has settled the old connection, so there is no pending
    /// hypothesis to carry over. VAD offsets begin again on the new connection.
    pub(crate) fn continued(&self) -> Self {
        let mut next = Self::new(self.finish_quiet, self.idle_limit);
        next.offset = self.sent_time();
        next.replacement = self.replacement || !next.offset.is_zero();
        next.next = self.next;
        next.last_end = self.last_end;
        next
    }

    pub(crate) fn configured(&self) -> bool {
        self.configured
    }

    pub(crate) fn go_away(&self) -> bool {
        self.go_away
    }

    pub(crate) fn may_close(&self) -> bool {
        self.closed
    }

    pub(crate) fn accepts_idle_close(&self, code: Option<u16>) -> bool {
        self.configured
            && !self.finishing
            && self.idle_due(Instant::now())
            && !self.has_pending()
            && !self.speaking()
            && matches!(code, Some(1000 | 1001 | 1008))
    }

    pub(crate) fn idle_due(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.last_audio) >= self.idle_limit / 10 * 9
    }

    pub(crate) fn speaking(&self) -> bool {
        self.speaking.is_some()
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn frames(&self) -> u64 {
        self.frames
    }

    pub(crate) fn sent(&mut self, frames: usize, nonzero_pcm: bool) {
        self.frames = self.frames.saturating_add(frames as u64);
        self.nonzero_pcm_sent |= nonzero_pcm && frames != 0;
        self.last_audio = Instant::now();
    }

    fn sent_time(&self) -> Duration {
        self.offset
            .saturating_add(SampleRate::HZ_16000.duration_of(self.frames))
    }

    pub(crate) fn begin_finish(&mut self) {
        self.finishing = true;
        self.finish_started = Instant::now();
    }

    pub(crate) fn end_sent(&mut self) {
        self.finish_started = Instant::now();
    }

    pub(crate) fn close(&mut self) {
        self.closed = true;
    }

    /// After reconnect, nonzero PCM with no subsequent input final is
    /// unconfirmed continuity. Nonzero PCM is not evidence of speech; this
    /// deliberately fails conservatively rather than silently losing text.
    /// A valid receipt after the first nonzero PCM qualifies observation of
    /// this connection, not coverage of every later sample.
    pub(crate) fn needs_replacement_final(&self) -> bool {
        self.replacement && self.nonzero_pcm_sent && !self.input_final_after_nonzero
    }

    /// Quiet is an observation heuristic, not evidence that every submitted
    /// sample was transcribed. VAD and model-output completion are irrelevant
    /// to the input-final contract. A nonempty partial always needs a final.
    pub(crate) fn settled(&self, now: Instant) -> bool {
        self.finishing
            && !self.has_pending()
            && !self.needs_replacement_final()
            && (self.frames == 0
                || now.saturating_duration_since(self.last_event.max(self.finish_started))
                    >= self.finish_quiet)
    }

    fn fresh(&mut self) -> UtteranceId {
        let id = UtteranceId(self.next);
        self.next += 1;
        id
    }

    pub(crate) fn on_event(&mut self, event: Event) -> Vec<AsrEvent> {
        self.last_event = Instant::now();
        match event {
            Event::SetupComplete => {
                self.configured = true;
                self.last_audio = Instant::now();
            }
            Event::GoAway => self.go_away = true,
            Event::ActivityStarted(at) => {
                // Older activity must not replace a more recent advisory start.
                if self.speaking.is_none_or(|start| at >= start) {
                    self.speaking = Some(at);
                }
            }
            Event::ActivityEnded(at) => {
                if self.speaking.is_some_and(|start| at >= start) {
                    self.speaking = None;
                }
            }
            Event::Interim(text) if !text.is_empty() => {
                let utterance = if let Some(utterance) = self.pending {
                    utterance
                } else {
                    let utterance = self.fresh();
                    self.pending = Some(utterance);
                    utterance
                };
                return vec![AsrEvent::Partial(Partial { utterance, text })];
            }
            Event::Final(text) => {
                // An explicit empty input final is still a receipt. A receipt
                // observed before nonzero input cannot qualify later audio.
                self.input_final_after_nonzero |= self.nonzero_pcm_sent;
                let utterance = match self.pending.take() {
                    Some(utterance) => utterance,
                    None if !text.is_empty() => self.fresh(),
                    // No pending client ID to retire. An empty receipt does
                    // not manufacture an utterance, even during advisory VAD.
                    None => return Vec::new(),
                };
                let start = self.last_end;
                let end = self.sent_time().max(start);
                self.last_end = end;
                return vec![AsrEvent::Segment(Segment {
                    utterance,
                    text,
                    start,
                    end,
                })];
            }
            // No model-output event proves an input final. Errors are
            // propagated by the transport handler.
            Event::Interim(_)
            | Event::GenerationComplete
            | Event::TurnComplete
            | Event::Error(_) => {}
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> LiveState {
        LiveState::new(FINISH_QUIET, Duration::from_secs(120))
    }

    fn partial(state: &mut LiveState, text: &str, id: u64) {
        assert_eq!(
            state.on_event(Event::Interim(text.into())),
            [AsrEvent::Partial(Partial {
                utterance: UtteranceId(id),
                text: text.into()
            })]
        );
    }

    fn final_at(state: &mut LiveState, text: &str, id: u64, start: u64, end: u64) {
        assert_eq!(
            state.on_event(Event::Final(text.into())),
            [AsrEvent::Segment(Segment {
                utterance: UtteranceId(id),
                text: text.into(),
                start: Duration::from_millis(start),
                end: Duration::from_millis(end),
            })]
        );
    }

    #[test]
    fn sequential_hypotheses_and_finals_have_client_ids_and_coarse_times() {
        let mut state = state();
        state.sent(16_000, true);
        partial(&mut state, "hel", 0);
        partial(&mut state, "hello", 0);
        state.sent(16_000, true);
        final_at(&mut state, "Hello.", 0, 0, 2000);
        // No VAD or partial is required for a later nonempty final.
        final_at(&mut state, "Next.", 1, 2000, 2000);
        state.sent(8_000, true);
        partial(&mut state, "last", 2);
        final_at(&mut state, "Last.", 2, 2000, 2500);
    }

    #[test]
    fn delayed_overlapping_vad_never_assigns_ids_or_times() {
        let mut state = state();
        state.sent(32_000, true);
        assert!(
            state
                .on_event(Event::ActivityStarted(Duration::ZERO))
                .is_empty()
        );
        assert!(
            state
                .on_event(Event::ActivityEnded(Duration::from_millis(500)))
                .is_empty()
        );
        assert!(
            state
                .on_event(Event::ActivityStarted(Duration::from_secs(1)))
                .is_empty()
        );
        partial(&mut state, "unlabelled", 0);
        assert!(
            state
                .on_event(Event::ActivityEnded(Duration::from_millis(1500)))
                .is_empty()
        );
        final_at(&mut state, "First receipt.", 0, 0, 2000);
        state.sent(8_000, true);
        final_at(&mut state, "Second receipt.", 1, 2000, 2500);
        assert!(
            state
                .on_event(Event::ActivityStarted(Duration::from_millis(50)))
                .is_empty()
        );
        final_at(&mut state, "Late VAD.", 2, 2500, 2500);
    }

    #[test]
    fn matched_empty_final_retires_partial_but_orphan_empty_has_no_id() {
        let mut state = state();
        state.sent(16_000, true);
        assert!(state.on_event(Event::Final(String::new())).is_empty());
        assert!(
            state
                .on_event(Event::ActivityStarted(Duration::ZERO))
                .is_empty()
        );
        assert!(state.on_event(Event::Final(String::new())).is_empty());
        partial(&mut state, "speculative", 0);
        assert!(state.on_event(Event::Interim(String::new())).is_empty());
        final_at(&mut state, "", 0, 0, 1000);
        assert!(!state.has_pending());
        assert!(state.on_event(Event::Final(String::new())).is_empty());
        final_at(&mut state, "Next.", 1, 1000, 1000);
    }

    #[test]
    fn wordless_vad_and_model_output_events_never_manufacture_segments() {
        let mut state = state();
        state.sent(32_000, true);
        for event in [
            Event::ActivityStarted(Duration::ZERO),
            Event::ActivityEnded(Duration::from_millis(500)),
            Event::GenerationComplete,
            Event::ActivityStarted(Duration::from_secs(1)),
            Event::TurnComplete,
        ] {
            assert!(state.on_event(event).is_empty());
        }
        state.begin_finish();
        assert!(!state.settled(Instant::now()));
        assert!(state.settled(Instant::now() + FINISH_QUIET));
        assert_eq!(state.next, 0);
    }

    #[test]
    fn pending_words_cannot_settle_on_quiet_vad_or_generation_completion() {
        let mut state = state();
        state.sent(16_000, true);
        partial(&mut state, "unconfirmed", 0);
        for event in [
            Event::ActivityStarted(Duration::ZERO),
            Event::GenerationComplete,
            Event::ActivityEnded(Duration::from_millis(600)),
            Event::TurnComplete,
        ] {
            assert!(state.on_event(event).is_empty());
        }
        state.begin_finish();
        assert!(!state.settled(Instant::now() + FINISH_QUIET));
        assert!(state.has_pending());
        final_at(&mut state, "Final.", 0, 0, 1000);
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn renewed_hypothesis_after_earlier_final_stays_pending() {
        let mut state = state();
        state.sent(16_000, true);
        final_at(&mut state, "Confirmed.", 0, 0, 1000);
        partial(&mut state, "new", 1);
        assert!(state.on_event(Event::GenerationComplete).is_empty());
        state.begin_finish();
        assert!(!state.settled(Instant::now() + FINISH_QUIET));
        final_at(&mut state, "", 1, 1000, 1000);
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn finishing_quiet_starts_when_end_signal_is_sent() {
        let mut state = state();
        state.sent(16_000, true);
        state.begin_finish();
        state.finish_started = Instant::now().checked_sub(FINISH_QUIET).unwrap();
        state.last_event = state.finish_started;
        assert!(state.settled(Instant::now()));
        state.end_sent();
        assert!(!state.settled(Instant::now()));
        assert!(state.settled(Instant::now() + FINISH_QUIET));
    }

    #[test]
    fn a_late_final_restarts_quiet_and_rotation_preserves_history_clock() {
        let mut first = state();
        first.sent(16_000, true);
        final_at(&mut first, "One.", 0, 0, 1000);
        first.sent(16_000, true);
        first.begin_finish();
        first.on_event(Event::ActivityStarted(Duration::from_millis(1500)));
        final_at(&mut first, "Two.", 1, 1000, 2000);
        assert!(!first.settled(Instant::now()));
        assert!(first.settled(Instant::now() + FINISH_QUIET));
        let mut second = first.continued();
        assert!(!second.speaking());
        assert!(!second.has_pending());
        second.sent(8_000, true);
        partial(&mut second, "three", 2);
        final_at(&mut second, "Three.", 2, 2000, 2500);
    }

    #[test]
    fn internal_vad_and_pending_hypotheses_only_guard_idle_recovery() {
        let mut state = state();
        state.on_event(Event::SetupComplete);
        state.last_audio = Instant::now()
            .checked_sub(Duration::from_secs(120))
            .unwrap();
        assert!(state.accepts_idle_close(Some(1008)));
        assert!(!state.accepts_idle_close(Some(1011)));
        state.on_event(Event::ActivityStarted(Duration::from_secs(1)));
        assert!(state.speaking());
        state.on_event(Event::ActivityEnded(Duration::ZERO));
        assert!(state.speaking());
        assert!(!state.accepts_idle_close(Some(1008)));
        state.on_event(Event::ActivityEnded(Duration::from_secs(2)));
        partial(&mut state, "words", 0);
        assert!(!state.accepts_idle_close(Some(1008)));
        final_at(&mut state, "Words.", 0, 0, 0);
        assert!(state.accepts_idle_close(Some(1008)));
        state.begin_finish();
        assert!(!state.accepts_idle_close(Some(1008)));
    }
    #[test]
    fn replacement_continuity_receipt_matrix() {
        for replacement in [false, true] {
            for nonzero in [false, true] {
                for receipt in [0, 1, 2, 3] {
                    let mut state = if replacement {
                        {
                            let mut previous = state();
                            previous.sent(1, false);
                            previous.continued()
                        }
                    } else {
                        state()
                    };
                    if receipt == 1 {
                        state.on_event(Event::Final(String::new()));
                    }
                    state.sent(1600, nonzero);
                    if receipt == 2 {
                        state.on_event(Event::Final(String::new()));
                    }
                    if receipt == 3 {
                        state.on_event(Event::Final("words".into()));
                    }
                    state.begin_finish();
                    state.on_event(Event::GenerationComplete);
                    let needs = replacement && nonzero && receipt < 2;
                    assert_eq!(state.needs_replacement_final(), needs);
                    assert_eq!(state.settled(Instant::now() + FINISH_QUIET), !needs);
                }
            }
        }
    }
    #[test]
    fn idle_reopen_without_prior_audio_is_fresh_and_final_receipt_is_connection_local() {
        let mut fresh = state().continued().continued();
        fresh.sent(1600, true);
        assert!(!fresh.needs_replacement_final());
        let mut resumed = fresh.continued();
        resumed.sent(1600, true);
        assert!(resumed.needs_replacement_final());
        resumed.on_event(Event::Final("words".into()));
        resumed.sent(1600, true);
        assert!(!resumed.needs_replacement_final());
        let mut again = resumed.continued();
        again.sent(1600, true);
        assert!(again.needs_replacement_final());
    }
}
