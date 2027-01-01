//! The HTTP transport for Gemini speech synthesis.

use std::{sync::Arc, time::Duration};

use reqwest::Url;

use crate::{
    Flow, SampleRate, Secret, SpeechError,
    tts::{TtsBackend, TtsCapabilities, TtsOptions, TtsStream, Voice},
};

use super::protocol::{self, BACKEND};
use crate::cloud::{
    CloudRuntime,
    gemini::{GEMINI_API, api_key_headers},
    http::transport,
    pcm::Pcm16Decoder,
};

/// The prebuilt voices the Gemini TTS models document, `Kore` first as
/// the default.
const GEMINI_VOICES: &[&str] = &[
    "Kore",
    "Zephyr",
    "Puck",
    "Charon",
    "Fenrir",
    "Leda",
    "Orus",
    "Aoede",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
];

/// The longest text one request carries, in characters. The models
/// document no character limit; this bounds one request, and the
/// session's chunker sends shorter pieces anyway.
const MAX_INPUT_CHARS: usize = 4_096;

/// The largest response body read, in bytes.
const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// Settings for [`GeminiSpeech`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GeminiSpeechConfig {
    /// The API root. Default:
    /// `https://generativelanguage.googleapis.com/v1beta`.
    /// `interactions` is appended.
    pub endpoint: String,
    /// The TTS model sent with each request, such as
    /// `gemini-3.8-flash-tts`.
    pub model: String,
    /// Sent as the `x-goog-api-key` header.
    pub api_key: Arc<Secret>,
    /// The voices offered; the first is the default. Default: the
    /// prebuilt voices, `Kore` first. Custom voice IDs the service
    /// issued (`voice_...`) may be listed here too.
    pub voices: Vec<Voice>,
    /// Requested PCM sample rate. Default: 24 kHz. The documented API
    /// also accepts other rates, including 16 and 8 kHz; a declared response
    /// rate must match the requested rate.
    pub sample_rate: SampleRate,
    /// The limit for one whole request. Default: 30 s.
    pub timeout: Duration,
}

impl GeminiSpeechConfig {
    /// Settings for `model` on the Gemini API.
    pub fn new(model: impl Into<String>, api_key: impl Into<Arc<Secret>>) -> Self {
        Self {
            endpoint: GEMINI_API.into(),
            model: model.into(),
            api_key: api_key.into(),
            voices: GEMINI_VOICES.iter().map(|id| Voice::new(*id)).collect(),
            sample_rate: SampleRate::HZ_24000,
            timeout: Duration::from_secs(30),
        }
    }

    /// Sets the API root.
    #[must_use]
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Sets the voices; the first is the default.
    #[must_use]
    pub fn with_voices(mut self, voices: Vec<Voice>) -> Self {
        self.voices = voices;
        self
    }

    /// Sets the rate of the returned PCM.
    #[must_use]
    pub fn with_sample_rate(mut self, rate: SampleRate) -> Self {
        self.sample_rate = rate;
        self
    }

    /// Sets the timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

struct Inner {
    config: GeminiSpeechConfig,
    url: Url,
    client: reqwest::Client,
    runtime: CloudRuntime,
    caps: TtsCapabilities,
}

/// Speech synthesis through the Gemini Interactions API.
///
/// Each chunk of text is one unary request asking for raw PCM, and the
/// audio is fed to the session once the response arrives, in slices:
/// synthesis does not stream, so `streams_audio` is false and a session
/// hears a chunk all at once. The service has no speed control, so a
/// speed other than 1.0 is rejected. Requests are stateless
/// (`store: false`): the service does not retain them.
#[derive(Clone)]
pub struct GeminiSpeech {
    inner: Arc<Inner>,
}

impl GeminiSpeech {
    /// A backend with `config`, running requests on `runtime`.
    ///
    /// # Errors
    ///
    /// [`SpeechError::InvalidInput`] for a bad endpoint, an empty model
    /// or key, no voices, or a zero timeout.
    pub fn new(config: GeminiSpeechConfig, runtime: CloudRuntime) -> Result<Self, SpeechError> {
        let url = protocol::interactions_endpoint(&config.endpoint)?;
        let invalid = |message: &str| Err(SpeechError::InvalidInput(message.into()));
        if config.model.trim().is_empty() {
            return invalid("the model name is empty");
        }
        if config.api_key.expose().trim().is_empty() {
            return invalid("the API key is empty");
        }
        if config.voices.is_empty() {
            return invalid("the voice list is empty");
        }
        if config.timeout.is_zero() {
            return invalid("the timeout must be positive");
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .default_headers(api_key_headers(&config.api_key)?)
            .connect_timeout(config.timeout)
            .build()
            .map_err(|e| SpeechError::backend(BACKEND, false, e))?;
        let caps = TtsCapabilities::new(config.sample_rate, MAX_INPUT_CHARS);
        Ok(Self {
            inner: Arc::new(Inner {
                config,
                url,
                client,
                runtime,
                caps,
            }),
        })
    }
}

impl std::fmt::Debug for GeminiSpeech {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiSpeech")
            .field("url", &self.inner.url.as_str())
            .field("model", &self.inner.config.model)
            .finish_non_exhaustive()
    }
}

impl TtsBackend for GeminiSpeech {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn capabilities(&self) -> &TtsCapabilities {
        &self.inner.caps
    }

    fn voices(&self) -> &[Voice] {
        &self.inner.config.voices
    }

    fn open(&self, opts: &TtsOptions) -> Result<Box<dyn TtsStream>, SpeechError> {
        let voice = match &opts.voice {
            Some(voice) => voice.clone(),
            None => self.inner.config.voices[0].id.clone(),
        };
        Ok(Box::new(Stream {
            inner: self.inner.clone(),
            voice,
        }))
    }
}

struct Stream {
    inner: Arc<Inner>,
    voice: String,
}

fn timed_out() -> SpeechError {
    SpeechError::backend(BACKEND, true, "the request timed out")
}

impl Stream {
    async fn exchange(
        &self,
        chunk: &str,
        sink: &mut dyn FnMut(&[f32]) -> Flow,
    ) -> Result<(), SpeechError> {
        let inner = &*self.inner;
        let config = &inner.config;
        let request = inner
            .client
            .post(inner.url.clone())
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(protocol::request_body(
                &config.model,
                &self.voice,
                chunk,
                config.sample_rate.hz(),
            ));
        // The configured deadline covers the complete HTTP exchange,
        // not an independent timeout for each response chunk.
        let body = tokio::time::timeout(config.timeout, async {
            let mut response = request.send().await.map_err(|e| transport(BACKEND, &e))?;
            let status = response.status();
            let mut body = Vec::new();
            while let Some(piece) = response.chunk().await.map_err(|e| transport(BACKEND, &e))? {
                if body.len().saturating_add(piece.len()) > MAX_RESPONSE_BYTES {
                    if status.is_success() {
                        return Err(SpeechError::backend(
                            BACKEND,
                            false,
                            "the response exceeds the size limit",
                        ));
                    }
                    return Err(crate::cloud::gemini::parse_error(
                        BACKEND,
                        status.as_u16(),
                        &body,
                    ));
                }
                body.extend_from_slice(&piece);
            }
            if !status.is_success() {
                return Err(crate::cloud::gemini::parse_error(
                    BACKEND,
                    status.as_u16(),
                    &body,
                ));
            }
            Ok(body)
        })
        .await
        .map_err(|_| timed_out())??;
        let pcm = protocol::parse_audio(&body, config.sample_rate.hz())?;
        let mut decoder = Pcm16Decoder::new(BACKEND);
        let samples = decoder.push(&pcm);
        // Backpressure reaches the session sink in bounded slices, even
        // though the audio arrived all at once.
        let slice = usize::try_from(config.sample_rate.frames_in(Duration::from_millis(100)))
            .unwrap_or(usize::MAX)
            .max(1);
        for piece in samples.chunks(slice) {
            if sink(piece) == Flow::Stop {
                return Ok(());
            }
        }
        decoder.finish()
    }
}

impl TtsStream for Stream {
    fn synthesize(
        &mut self,
        chunk: &str,
        sink: &mut dyn FnMut(&[f32]) -> Flow,
    ) -> Result<(), SpeechError> {
        if chunk.trim().is_empty() {
            return Ok(());
        }
        tracing::debug!(
            backend = BACKEND,
            chars = chunk.chars().count(),
            "requesting speech"
        );
        self.inner.runtime.block_on(self.exchange(chunk, sink))
    }
}
