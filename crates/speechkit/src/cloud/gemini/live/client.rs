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
    state::LiveState,
};
use crate::cloud::{
    CloudRuntime,
    ws::{Handler, Incoming, Pushed, Ws, check_session},
};

/// How long the service keeps one connection.
const CONNECTION_LIMIT: Duration = Duration::from_secs(10 * 60);

/// Settings for [`GeminiLiveTranscribe`].
#[derive(Clone)]
#[non_exhaustive]
pub struct GeminiLiveTranscribeConfig {
    /// The endpoint. Default: the Gemini Live API WebSocket.
    pub endpoint: String,
    /// The live transcription model, such as
    /// `gemini-transcribe-live-1`.
    pub model: String,
    /// Sent as the `key` query parameter of the connection URL, never
    /// stored in the endpoint or logged.
    pub api_key: Arc<Secret>,
    /// The default language, overridden by a session's language. A
    /// BCP-47 code such as `ru-RU`; none means automatic detection.
    pub language: Option<String>,
    /// How far behind the audio sent the service may report speech
    /// activity. While it reports nothing, activity is taken as known
    /// up to the audio sent minus this. Default: 1 s.
    pub activity_lag: Duration,
    /// The limit for connecting and for each wait on the service.
    /// Default: 30 s.
    pub timeout: Duration,
    /// How long the service keeps one connection. Default: 10 minutes.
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
            activity_lag: Duration::from_secs(1),
            timeout: Duration::from_secs(30),
            connection_limit: CONNECTION_LIMIT,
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

    /// Sets how far behind the audio the service may report speech.
    #[must_use]
    pub fn with_activity_lag(mut self, lag: Duration) -> Self {
        self.activity_lag = lag;
        self
    }

    /// Sets the timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets how long the service keeps one connection, for tests of the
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
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("api_key", &self.api_key)
            .field("language", &self.language)
            .field("activity_lag", &self.activity_lag)
            .field("timeout", &self.timeout)
            .field("connection_limit", &self.connection_limit)
            .finish()
    }
}

/// Streaming transcription through the Gemini Live API.
///
/// Each session opens its own WebSocket; audio streams as 16 kHz PCM16
/// in the chunks the session feeds, interim hypotheses arrive as
/// partial results while the speaker talks, and each finalized
/// transcript becomes a segment. The service reports speech activity
/// with audio offsets, and this backend reports it (assuming a stated
/// maximum lag, [`with_activity_lag`](GeminiLiveTranscribeConfig::with_activity_lag));
/// it sends no word timestamps, so a segment ends at the audio sent
/// when its final arrived. The service paces its processing by the
/// audio's arrival: feed it at realtime pace, as a microphone does,
/// or finals can lag, garble, or never arrive.
///
/// The service keeps a connection for ten minutes. A stream reconnects
/// when the service warns it will close the connection, or at nine
/// tenths of that limit, checked when audio is pushed: the old
/// connection is wound down first, so its last segment is finalized by
/// the service before it closes (speech the service ended without a
/// final transcript closes empty; interim text is never promoted),
/// and times and utterance IDs go on across connections. An idle
/// stream past the limit is failed by the
/// service closing it, retryably, keeping what was confirmed.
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
        let mut caps = AsrCapabilities::new(SampleRate::HZ_16000);
        caps.reports_partials = true;
        caps.reports_activity = true;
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
            state: LiveState::new(self.config.activity_lag),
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

/// `endpoint` with the key as its `key` query parameter, encoded by
/// the URL parser. The result exists only for the handshake; it is
/// never stored.
fn endpoint_with_key(endpoint: &str, key: &str) -> String {
    match reqwest::Url::parse(endpoint) {
        Ok(mut url) => {
            url.query_pairs_mut().append_pair("key", key);
            url.to_string()
        }
        Err(_) => endpoint.to_owned(),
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
    let url = endpoint_with_key(&config.endpoint, config.api_key.expose());
    let ws = Ws::connect_with_auth(runtime.clone(), BACKEND, &url, None, &[], config.timeout)?;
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
        let mut events = Vec::new();
        for event in protocol::parse(&value) {
            match event {
                Event::Error(error) => return Err(error),
                other => events.extend(self.state.on_event(other)),
            }
        }
        self.events.send_all(events);
        Ok(())
    }

    fn may_close(&self) -> bool {
        self.state.may_close()
    }

    fn failed(&mut self, error: &SpeechError) {
        self.events.fail(error.clone());
    }
}

struct LiveStream {
    conn: Pushed<Session>,
    /// When `conn` opened.
    connected: Instant,
    runtime: CloudRuntime,
    config: Arc<GeminiLiveTranscribeConfig>,
    language: Option<String>,
    hints: Vec<String>,
}

impl LiveStream {
    /// Whether the connection should be replaced: the service warned,
    /// or nine tenths of its limit have passed.
    fn due(&self) -> bool {
        let limit = self.config.connection_limit;
        self.connected.elapsed() >= limit / 10 * 9
            || self.conn.with(|session| session.state.go_away())
    }

    /// Waits until the service settles this connection or `timeout`
    /// passes, polling because settled also becomes true with the
    /// quiet intervals in [`LiveState::settled`].
    fn wait_settled(&self, timeout: Duration) -> Result<(), SpeechError> {
        let deadline = crate::speech::deadline::instant_after(Instant::now(), timeout);
        loop {
            self.conn.check()?;
            if self
                .conn
                .with(|session| session.state.settled(Instant::now()))
            {
                return Ok(());
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return Err(SpeechError::backend(
                    BACKEND,
                    true,
                    "the server did not finalize the speech in time",
                ));
            };
            let _ = self
                .conn
                .wait(left.min(Duration::from_millis(100)), |session| {
                    session.state.settled(Instant::now())
                });
        }
    }

    /// Asks the service to finalize the speech in flight, waits for
    /// it, and closes the connection. At the end of the stream
    /// (`last`) the session is done; otherwise the next connection
    /// carries the stream on. Interim text is never promoted to a
    /// segment: speech is committed by the service's final transcript,
    /// with one exception — speech the service itself ended whose
    /// generation completed without a final closes empty. Audio
    /// still in flight when the service does not finalize within the
    /// timeout fails the session retryably instead.
    fn wind_down(&mut self, last: bool) -> Result<(), SpeechError> {
        self.conn.check()?;
        let timeout = self.config.timeout;
        // Enter the finishing phase before the signal goes out: the
        // service may answer at once, and a final that arrives before
        // the phase changes would not settle the wait below.
        self.conn.with(|session| session.state.begin_finish());
        let frames = self.conn.with(|session| session.state.frames());
        if frames > 0 {
            self.conn
                .send_json(&protocol::audio_stream_end(), timeout)?;
            self.wait_settled(timeout)?;
        }
        if last {
            self.conn.with(|session| session.state.close());
        }
        self.conn.close(timeout);
        Ok(())
    }

    /// Winds this connection down and opens the next, which goes on
    /// where this one ends.
    fn reconnect(&mut self) -> Result<(), SpeechError> {
        tracing::debug!("reconnecting before the Live session limit");
        self.wind_down(false)?;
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
        Ok(())
    }
}

impl AsrStream for LiveStream {
    fn accept(&mut self, samples: &[f32]) -> Result<(), SpeechError> {
        self.conn.check()?;
        if samples.is_empty() {
            return Ok(());
        }
        if self.due() {
            self.reconnect()?;
        }
        self.conn
            .send_json(&protocol::audio_message(samples), self.config.timeout)?;
        self.conn.with(|session| {
            let events = session.state.sent(samples.len());
            session.events.send_all(events);
        });
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SpeechError> {
        self.wind_down(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_query_encoded_by_the_url_parser() {
        assert_eq!(
            endpoint_with_key("wss://example.com/ws", "AIza-simple_key-1"),
            "wss://example.com/ws?key=AIza-simple_key-1"
        );
        assert_eq!(
            endpoint_with_key("wss://example.com/ws?alt=json", "a+b&c=d e"),
            "wss://example.com/ws?alt=json&key=a%2Bb%26c%3Dd+e"
        );
        // An endpoint that does not parse is passed through; the
        // handshake reports it as invalid input, never with the key.
        assert_eq!(endpoint_with_key("not a url", "secret"), "not a url");
    }
}
