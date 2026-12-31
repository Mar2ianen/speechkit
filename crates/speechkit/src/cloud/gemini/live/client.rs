//! The Live API transport: one WebSocket per session, its messages
//! handled as they arrive.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{
    SampleRate, Secret, SpeechError,
    asr::{AsrBackend, AsrCapabilities, AsrEvents, AsrOptions, AsrStream},
};

use super::{
    protocol::{self, BACKEND, Event, MAX_HINTS},
    state::{FINISH_QUIET, LiveState},
};
use crate::cloud::{
    CloudRuntime,
    ws::{Handler, Incoming, Pushed, SocketEnd, Ws, check_session},
};

/// Local connection budget. The service has warned at nine minutes of
/// its ten-minute limit; leave a full minute for a proactive fresh setup.
const CONNECTION_LIMIT: Duration = Duration::from_secs(9 * 60);
const IDLE_LIMIT: Duration = Duration::from_secs(120);
/// Bound audio messages and pace even callers feeding files in large chunks.
const AUDIO_CHUNK_FRAMES: usize = 1_600;
/// Bound recovery of live audio delayed by reconnect; send at no more
/// than 1.25x real time, never an unpaced catch-up burst.
const MAX_CATCH_UP: Duration = Duration::from_secs(30);

/// Settings for [`GeminiLiveTranscribe`].
#[derive(Clone)]
#[non_exhaustive]
pub struct GeminiLiveTranscribeConfig {
    /// The endpoint. Default: the Gemini Live API WebSocket.
    pub endpoint: String,
    /// The live transcription model, such as
    /// `gemini-transcribe-live-1`.
    pub model: String,
    /// Sent as the sensitive `x-goog-api-key` header, never in the URL.
    pub api_key: Arc<Secret>,
    /// The default language, overridden by a session's language. A
    /// BCP-47 code such as `ru-RU`; none means automatic detection.
    pub language: Option<String>,
    /// The limit for connecting and for each wait on the service.
    /// Default: 30 s.
    pub timeout: Duration,
    /// Minimum quiet after end-of-audio, regardless of earlier segment completions.
    /// Default: 3 s. This is a conservative heuristic, not a server acknowledgement.
    /// A finishing operation may wait the service timeout plus this interval.
    pub finish_quiet: Duration,
    /// How long the service keeps an idle connection. Default: 120 seconds.
    #[doc(hidden)]
    pub idle_limit: Duration,
    /// Local connection budget. Default: 9 minutes (service limit: 10).
    #[doc(hidden)]
    pub connection_limit: Duration,
}

impl GeminiLiveTranscribeConfig {
    /// The default Live API endpoint.
    pub const DEFAULT_ENDPOINT: &'static str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

    /// Settings for `model` on the Gemini Live API.
    pub fn new(model: impl Into<String>, api_key: impl Into<Arc<Secret>>) -> Self {
        Self {
            endpoint: Self::DEFAULT_ENDPOINT.into(),
            model: model.into(),
            api_key: api_key.into(),
            language: None,
            timeout: Duration::from_secs(30),
            connection_limit: CONNECTION_LIMIT,
            finish_quiet: FINISH_QUIET,
            idle_limit: IDLE_LIMIT,
        }
    }

    /// Sets the endpoint.
    #[must_use]
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Sets the default language, a BCP-47 code such as `ru-RU`.
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Sets the timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets the positive end-of-audio quiet interval, separate from the
    /// service timeout.
    #[must_use]
    pub fn with_finish_quiet(mut self, quiet: Duration) -> Self {
        self.finish_quiet = quiet;
        self
    }

    /// Overrides the service's idle limit for local tests, not covered by semver.
    #[doc(hidden)]
    #[must_use]
    pub fn with_idle_limit(mut self, limit: Duration) -> Self {
        self.idle_limit = limit;
        self
    }

    /// Sets the local connection budget, for tests of the
    /// reconnect. Not covered by semver.
    #[doc(hidden)]
    #[must_use]
    pub fn with_connection_limit(mut self, limit: Duration) -> Self {
        self.connection_limit = limit;
        self
    }
}

impl std::fmt::Debug for GeminiLiveTranscribeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiLiveTranscribeConfig")
            .field("endpoint", &"<configured>")
            .field("model", &self.model)
            .field("api_key", &self.api_key)
            .field("language", &self.language)
            .field("timeout", &self.timeout)
            .field("connection_limit", &self.connection_limit)
            .field("finish_quiet", &self.finish_quiet)
            .field("idle_limit", &self.idle_limit)
            .finish()
    }
}

/// Continuous transcription through the Gemini Live API.
///
/// Each session opens a WebSocket and streams 16 kHz PCM16. Nonempty
/// interim hypotheses share a client ID until the next final receipt;
/// every nonempty final is committed in arrival order, and an explicit
/// empty final retires an existing partial. This is a client convention,
/// not an association with a service speech interval. The service does not
/// correlate input transcripts with VAD events or guarantee their order.
/// No public speech activity, turn detection or silence endpointing is
/// supported. Use batch transcription behind a VAD for speech-aligned turns.
///
/// Segment times are approximate: start is the previous committed end
/// (zero initially), and end is the audio submitted when the final arrives.
/// They remain monotonic across reconnects, but are not speech timestamps.
/// The backend normally paces audio at realtime speed, including file input;
/// bounded reconnect catch-up is at most 1.25x realtime. Its tolerance has
/// not been verified against a real endpoint.
///
/// The service keeps a connection for ten minutes. The default local
/// budget is nine minutes, so planned rotation precedes the observed
/// service warning. The stream rotates on a warning or at the first
/// advisory VAD pause after nine tenths of the local budget (forced after
/// 59/60); VAD is used only for rotation and idle recovery.
/// The old connection is wound down first. IDs and audio offsets continue
/// across connections. Finishing waits a configurable quiet interval after
/// end-of-audio; this is not a session-wide service acknowledgement. An
/// unresolved nonempty interim fails rather than becoming an empty or
/// fabricated segment. After reconnect, if nonzero PCM is sent but no
/// subsequent input final is observed, finishing fails with a retryable
/// error and preserves confirmed history. This verifies at least one receipt
/// after nonzero audio on a replacement, not every later sample. Nonzero PCM is not speech
/// detection; even noise may trigger this conservative check. An input
/// final and quiet interval are not an acknowledgement of every sample.
/// Unusually late unseen finals remain possible.
#[derive(Clone)]
pub struct GeminiLiveTranscribe {
    config: Arc<GeminiLiveTranscribeConfig>,
    runtime: CloudRuntime,
    caps: AsrCapabilities,
}

impl GeminiLiveTranscribe {
    /// A backend with `config`, running on `runtime`.
    ///
    /// # Errors
    ///
    /// [`SpeechError::InvalidInput`] for a bad endpoint, an empty model
    /// or key, or a zero timeout.
    pub fn new(
        config: GeminiLiveTranscribeConfig,
        runtime: CloudRuntime,
    ) -> Result<Self, SpeechError> {
        check_session(
            &config.endpoint,
            &config.model,
            &config.api_key,
            config.timeout,
        )?;
        let endpoint = reqwest::Url::parse(&config.endpoint)
            .map_err(|_| SpeechError::InvalidInput("invalid WebSocket endpoint".into()))?;
        if endpoint
            .query_pairs()
            .any(|(name, _)| name.eq_ignore_ascii_case("key"))
        {
            return Err(SpeechError::InvalidInput(
                "the API key belongs in the authentication header, not the endpoint".into(),
            ));
        }
        if config.finish_quiet.is_zero()
            || config.idle_limit.is_zero()
            || config.connection_limit.is_zero()
        {
            return Err(SpeechError::InvalidInput(
                "finish quiet and connection limits must be positive".into(),
            ));
        }
        let mut caps = AsrCapabilities::new(SampleRate::HZ_16000);
        caps.reports_partials = true;
        caps.accepts_language = true;
        caps.accepts_hints = true;
        caps.punctuated = true;
        Ok(Self {
            config: Arc::new(config),
            runtime,
            caps,
        })
    }
}

impl AsrBackend for GeminiLiveTranscribe {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn capabilities(&self) -> &AsrCapabilities {
        &self.caps
    }

    fn open(&self, opts: &AsrOptions, sink: AsrEvents) -> Result<Box<dyn AsrStream>, SpeechError> {
        crate::asr::validate(opts, &self.caps)?;
        if opts.hints.len() > MAX_HINTS {
            return Err(SpeechError::InvalidInput(format!(
                "at most {MAX_HINTS} hints are accepted, got {}",
                opts.hints.len()
            )));
        }
        let language = opts
            .language
            .clone()
            .or_else(|| self.config.language.clone());
        let session = Session {
            state: LiveState::new(self.config.finish_quiet, self.config.idle_limit),
            events: sink,
        };
        let conn = connect(
            &self.runtime,
            &self.config,
            language.as_deref(),
            &opts.hints,
            session,
        )?;
        Ok(Box::new(LiveStream {
            conn,
            connected: Instant::now(),
            next_audio_at: Instant::now(),
            catch_up: Duration::ZERO,
            runtime: self.runtime.clone(),
            config: self.config.clone(),
            language,
            hints: opts.hints.clone(),
        }))
    }
}

impl std::fmt::Debug for GeminiLiveTranscribe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiLiveTranscribe")
            .field("endpoint", &self.config.endpoint)
            .field("model", &self.config.model)
            .finish_non_exhaustive()
    }
}

/// Opens a connection that hands its messages to `session`, and sends
/// the setup.
fn connect(
    runtime: &CloudRuntime,
    config: &GeminiLiveTranscribeConfig,
    language: Option<&str>,
    hints: &[String],
    session: Session,
) -> Result<Pushed<Session>, SpeechError> {
    let ws = Ws::connect_with_auth(
        runtime.clone(),
        BACKEND,
        &config.endpoint,
        Some(("x-goog-api-key", config.api_key.expose().to_owned())),
        &[],
        config.timeout,
    )?;
    let mut conn = ws.push(session)?;
    conn.send_json(
        &protocol::setup_message(&config.model, language, hints),
        config.timeout,
    )?;
    conn.wait(config.timeout, |session| session.state.configured())?;
    Ok(conn)
}

/// What the reader task drives: the state, and where its events go.
struct Session {
    state: LiveState,
    events: AsrEvents,
}

impl Handler for Session {
    fn on_message(&mut self, message: Incoming) -> Result<(), SpeechError> {
        // The service sends its JSON messages in binary frames.
        let value = match message {
            Incoming::Json(value) => value,
            Incoming::Binary(bytes) => {
                if let Ok(value) = serde_json::from_slice(&bytes) {
                    value
                } else {
                    tracing::debug!(bytes = bytes.len(), "ignoring a non-JSON binary message");
                    return Ok(());
                }
            }
        };
        for event in protocol::parse(&value) {
            match event {
                Event::Error(error) => return Err(error),
                other => {
                    self.events.send_all(self.state.on_event(other));
                }
            }
        }
        Ok(())
    }

    fn may_close(&self) -> bool {
        self.state.may_close()
    }

    fn setup_complete(&self) -> bool {
        self.state.configured()
    }

    fn accepts_end(&self, end: &SocketEnd) -> bool {
        self.state.may_close() || self.state.accepts_idle_close(end.close_code)
    }

    fn failed(&mut self, error: &SpeechError) {
        self.events.fail(error.clone());
    }
}

struct LiveStream {
    conn: Pushed<Session>,
    /// When `conn` opened.
    connected: Instant,
    /// Earliest time to submit the next block.
    next_audio_at: Instant,
    /// Bounded audio delay from completed reconnects, repaid gradually.
    catch_up: Duration,
    runtime: CloudRuntime,
    config: Arc<GeminiLiveTranscribeConfig>,
    language: Option<String>,
    hints: Vec<String>,
}

impl LiveStream {
    /// Whether to rotate at a pause, or force rotation near the time limit.
    fn due(&self) -> bool {
        let limit = self.config.connection_limit;
        let age = self.connected.elapsed();
        self.conn.ended_cleanly()
            || self.conn.with(|session| {
                session.state.go_away()
                    || session.state.idle_due(Instant::now())
                    || rotation_due(age, limit, session.state.speaking())
            })
    }

    /// Atomically decide successful or timed-out terminal outcome and seal
    /// under the existing reader lock. Recorded reader errors take priority.
    fn wait_settled(&self, timeout: Duration) -> Result<(), SpeechError> {
        let deadline = crate::speech::deadline::instant_after(Instant::now(), timeout);
        loop {
            let mut outcome = None;
            if self.conn.seal_if(|session| {
                let Some(result) = finish_decision(&session.state, Instant::now(), deadline) else {
                    return false;
                };
                session.state.close();
                outcome = Some(result);
                true
            })? {
                // The predicate stores exactly one outcome before returning true.
                return outcome.unwrap_or_else(|| {
                    Err(SpeechError::backend(
                        BACKEND,
                        true,
                        "the finalization outcome was unavailable",
                    ))
                });
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                continue;
            }
            let _ = self
                .conn
                .wait(left.min(Duration::from_millis(100)), |session| {
                    session.state.settled(Instant::now())
                });
        }
    }

    /// Wait for the submitted audio to play out before sending more data or
    /// asking the service to finalize it. Each sleep is at most one block.
    fn pace(&self) {
        if let Some(wait) = self.next_audio_at.checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
    }

    /// Finalize speech in flight and close this connection, whether or not a
    /// replacement follows. Interim text is never promoted into final words.
    fn wind_down(&mut self) -> Result<(), SpeechError> {
        self.pace();
        let timeout = self.config.timeout;
        let result = self.finalize_current(timeout);
        if result.is_err() {
            self.conn.stop_reader();
            self.conn.close(timeout.min(Duration::from_secs(1)));
        } else {
            self.conn.close(timeout);
            self.conn.stop_reader();
        }
        result
    }

    fn finalize_current(&mut self, timeout: Duration) -> Result<(), SpeechError> {
        let (already_ended, frames) = self.conn.update(|session, ended| {
            if !ended {
                session.state.begin_finish();
            }
            (ended, session.state.frames())
        })?;
        let sealed = if already_ended || frames == 0 {
            // A clean idle close or an empty input normally needs no flush.
            // Still do not hide an unexpected pending hypothesis.
            self.conn.seal_if(|session| {
                if session.state.has_pending() {
                    return false;
                }
                session.state.close();
                true
            })?
        } else {
            false
        };
        if !sealed {
            self.conn
                .send_json_then(&protocol::audio_stream_end(), timeout, |session| {
                    session.state.end_sent();
                })?;
            // Give service responses their own timeout and reserve the quiet
            // interval after the send; do not make a short connect timeout
            // intrinsically incompatible with the finishing heuristic.
            self.wait_settled(timeout.saturating_add(self.config.finish_quiet))?;
        }
        let unconfirmed = self
            .conn
            .with(|session| session.state.needs_replacement_final());
        if unconfirmed {
            return Err(unconfirmed_replacement());
        }
        Ok(())
    }

    /// Winds this connection down and opens the next, which goes on
    /// where this one ends.
    fn reconnect(&mut self) -> Result<(), SpeechError> {
        tracing::debug!("reconnecting before the Live session limit");
        let started = Instant::now();
        self.wind_down()?;
        let (state, events) = self
            .conn
            .with(|session| (session.state.continued(), session.events.clone()));
        let session = Session { state, events };
        self.conn = connect(
            &self.runtime,
            &self.config,
            self.language.as_deref(),
            &self.hints,
            session,
        )?;
        self.connected = Instant::now();
        self.catch_up = self
            .catch_up
            .saturating_add(started.elapsed())
            .min(MAX_CATCH_UP);
        Ok(())
    }
}

// Evaluated inside the reader sealing lock by wait_settled; the clock and
// all input receipts belong to the same terminal decision.
fn finish_decision(
    state: &LiveState,
    now: Instant,
    deadline: Instant,
) -> Option<Result<(), SpeechError>> {
    if state.settled(now) {
        Some(Ok(()))
    } else if now < deadline {
        None
    } else if state.needs_replacement_final() {
        Some(Err(unconfirmed_replacement()))
    } else {
        Some(Err(SpeechError::backend(
            BACKEND,
            true,
            "the server did not finalize the input transcript in time",
        )))
    }
}

fn unconfirmed_replacement() -> SpeechError {
    SpeechError::backend(
        BACKEND,
        true,
        "transcription continuity is unconfirmed: nonzero PCM was sent on the replacement connection without a subsequent input final",
    )
}

fn rotation_due(age: Duration, limit: Duration, speaking: bool) -> bool {
    age >= limit.saturating_sub(limit / 60)
        || (age >= limit.saturating_sub(limit / 10) && !speaking)
}

fn next_audio_deadline(
    previous: Instant,
    now: Instant,
    duration: Duration,
    catch_up: &mut Duration,
) -> Instant {
    use crate::speech::deadline::instant_after;
    let max_saving = duration / 5;
    let saving = (*catch_up).min(max_saving);
    *catch_up = catch_up.saturating_sub(saving);
    // During catch-up, rebase to actual time to avoid accumulating an
    // immediate-send debt. Otherwise keep a cumulative realtime clock,
    // rebasing after an idle gap. Even scheduling jitter never permits a
    // spacing shorter than 4/5 of the submitted audio duration.
    let start = if !saving.is_zero() || now.saturating_duration_since(previous) > duration {
        now.max(previous)
    } else {
        previous
    };
    instant_after(start, duration.saturating_sub(saving))
        .max(instant_after(now, duration.saturating_sub(max_saving)))
}

impl AsrStream for LiveStream {
    fn accept(&mut self, samples: &[f32]) -> Result<(), SpeechError> {
        self.conn.check()?;
        if samples.is_empty() {
            return Ok(());
        }
        for chunk in samples.chunks(AUDIO_CHUNK_FRAMES) {
            self.pace();
            self.conn.check()?;
            if self.due() {
                self.reconnect()?;
            }
            let duration = SampleRate::HZ_16000.duration_of(chunk.len() as u64);
            let now = Instant::now();
            let next = next_audio_deadline(self.next_audio_at, now, duration, &mut self.catch_up);
            let (message, nonzero_pcm) = protocol::audio_message(chunk);
            self.conn
                .send_json_then(&message, self.config.timeout, |session| {
                    session.state.sent(chunk.len(), nonzero_pcm);
                })?;
            // The transport send itself may block. Do not follow a late
            // send with an immediate burst; preserve the minimum spacing
            // measured from completion as well as cumulative audio time.
            self.next_audio_at = next.max(crate::speech::deadline::instant_after(
                Instant::now(),
                duration.saturating_sub(duration / 5),
            ));
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SpeechError> {
        self.wind_down()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_waits_for_pause_until_the_hard_limit() {
        let limit = Duration::from_secs(600);
        for (age, speaking, expected) in [
            (539, false, false),
            (540, false, true),
            (540, true, false),
            (589, true, false),
            (590, true, true),
            (600, false, true),
        ] {
            assert_eq!(
                rotation_due(Duration::from_secs(age), limit, speaking),
                expected,
                "age={age} speaking={speaking}"
            );
        }
    }

    #[test]
    fn finish_decision_observes_receipts_at_the_exact_deadline() {
        let quiet = Duration::from_secs(3);
        let mut previous = LiveState::new(quiet, Duration::from_secs(120));
        previous.sent(1600, true);
        let mut resumed = previous.continued();
        resumed.sent(1600, true);
        resumed.begin_finish();
        let base = Instant::now();
        let deadline = base + Duration::from_secs(10);
        assert!(
            finish_decision(
                &resumed,
                deadline.checked_sub(Duration::from_millis(1)).unwrap(),
                deadline
            )
            .is_none()
        );
        let failure = finish_decision(&resumed, deadline, deadline)
            .unwrap()
            .unwrap_err();
        assert!(
            std::error::Error::source(&failure)
                .unwrap()
                .to_string()
                .contains("transcription continuity is unconfirmed")
        );
        resumed.on_event(Event::Final("words".into()));
        let final_at = Instant::now();
        assert!(finish_decision(&resumed, final_at, deadline).is_none());
        assert!(
            finish_decision(&resumed, deadline, deadline)
                .unwrap()
                .is_ok()
        );
        // A final received just before a tighter deadline cannot silently
        // skip the required quiet observation interval.
        let tight = final_at + Duration::from_millis(1);
        let err = finish_decision(&resumed, tight, tight)
            .unwrap()
            .unwrap_err();
        assert!(
            std::error::Error::source(&err)
                .unwrap()
                .to_string()
                .contains("did not finalize")
        );
    }

    #[test]
    fn default_planned_rotation_precedes_observed_service_warning() {
        assert!(!rotation_due(
            Duration::from_secs(530),
            CONNECTION_LIMIT,
            true
        ));
        assert!(rotation_due(
            Duration::from_secs(531),
            CONNECTION_LIMIT,
            true
        ));
        assert!(!rotation_due(
            Duration::from_secs(485),
            CONNECTION_LIMIT,
            false
        ));
        assert!(rotation_due(
            Duration::from_secs(486),
            CONNECTION_LIMIT,
            false
        ));
    }

    #[test]
    fn catch_up_reduces_reconnect_delay_without_unpaced_bursts() {
        let origin = Instant::now();
        let block = Duration::from_millis(100);
        let mut debt = Duration::from_secs(3);
        let mut at = origin;
        for _ in 0..150 {
            let next = next_audio_deadline(at, at, block, &mut debt);
            assert_eq!(next.duration_since(at), Duration::from_millis(80));
            at = next;
        }
        assert!(debt.is_zero());
        assert_eq!(at.duration_since(origin), Duration::from_secs(12));
        assert_eq!(
            next_audio_deadline(at, at, block, &mut debt).duration_since(at),
            block
        );
        let late = at + Duration::from_millis(90);
        let next = next_audio_deadline(at, late, block, &mut debt);
        assert!(next.duration_since(late) >= Duration::from_millis(80));
        let idle = at + Duration::from_secs(60);
        assert_eq!(
            next_audio_deadline(at, idle, block, &mut debt).duration_since(idle),
            block
        );
    }

    #[test]
    fn endpoint_credentials_are_rejected_without_echoing_them() {
        for endpoint in [
            "wss://example.com/ws?key=synthetic-test",
            "wss://example.com/ws?alt=json&%6bey=synthetic-test",
        ] {
            let config = GeminiLiveTranscribeConfig::new("m", Arc::new(Secret::new("dummy")))
                .with_endpoint(endpoint);
            assert!(!format!("{config:?}").contains("synthetic-test"));
            let err =
                GeminiLiveTranscribe::new(config, CloudRuntime::owned(1).unwrap()).unwrap_err();
            assert!(matches!(err, SpeechError::InvalidInput(_)));
            assert!(!format!("{err:?}").contains("synthetic-test"));
        }
    }
}
