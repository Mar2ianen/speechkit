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
/// transcript becomes a segment. The service reports no speech
/// activity and no timestamps, so this backend reports neither:
/// `turn_end`, `end_after_silence`, and `no_speech_timeout` are
/// unsupported, and a segment's times run from the previous segment's
/// end to the audio sent when its final arrived.
///
/// The service keeps a connection for ten minutes. A stream reconnects
/// when the service warns it will close the connection, or at nine
/// tenths of that limit; the speech in flight becomes a segment with
/// its latest interim text, and times and utterance IDs go on across
/// connections.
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
            state: LiveState::new(),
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

/// `endpoint` with the key as its `key` query parameter, percent-encoded.
/// The result exists only for the handshake; it is never stored.
fn endpoint_with_key(endpoint: &str, key: &str) -> String {
    let separator = if endpoint.contains('?') { '&' } else { '?' };
    let mut encoded = String::with_capacity(key.len());
    for byte in key.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                encoded.push(byte as char);
            }
            other => {
                use std::fmt::Write as _;
                let _ = write!(encoded, "%{other:02X}");
            }
        }
    }
    format!("{endpoint}{separator}key={encoded}")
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
        let Incoming::Json(value) = message else {
            return Ok(());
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

    /// Ends the speech in flight on this connection and opens the next,
    /// which goes on where this one ends.
    fn reconnect(&mut self) -> Result<(), SpeechError> {
        tracing::debug!("reconnecting before the Live session limit");
        self.conn.check()?;
        // The split segment goes out while no message is being handled,
        // so a late final for the old connection cannot overtake it.
        let (state, events) = self.conn.with(|session| {
            let split = session.state.split();
            session.events.send_all(split);
            (session.state.continued(), session.events.clone())
        });
        self.conn.close(self.config.timeout);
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
        self.conn.with(|session| session.state.sent(samples.len()));
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SpeechError> {
        self.conn.check()?;
        let timeout = self.config.timeout;
        // Enter the finishing phase before the signal goes out: the
        // service may answer at once, and a final that arrives before
        // the phase changes would not settle the wait below.
        self.conn.with(|session| session.state.begin_finish());
        self.conn
            .send_json(&protocol::audio_stream_end(), timeout)?;
        self.conn.wait(timeout, |session| session.state.settled())?;
        self.conn.with(|session| session.state.close());
        self.conn.close(timeout);
        Ok(())
    }
}
