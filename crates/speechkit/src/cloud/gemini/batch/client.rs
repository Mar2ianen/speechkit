//! The HTTP transport for Gemini batch transcription.

use std::{sync::Arc, time::Duration};

use reqwest::Url;

use crate::{
    SampleRate, Secret, SpeechError,
    asr::{
        AsrBackend, AsrCapabilities, AsrEvent, AsrEvents, AsrOptions, AsrStream, Segment,
        UtteranceId,
    },
    audio::encode_samples,
    vad::OfflineRecognizer,
};

use super::protocol::{self, BACKEND, MAX_HINTS};
use crate::cloud::{
    CloudRuntime,
    gemini::{GEMINI_API, api_key_headers},
    http::transport,
};

/// Bytes of a PCM16 WAV header.
const WAV_HEADER: usize = 44;

/// The largest inline request body, including base64 and JSON: 20 MB.
const MAX_REQUEST_BYTES: usize = 20_000_000;

/// Settings for [`GeminiTranscribe`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GeminiTranscribeConfig {
    /// The API root. Default: `https://generativelanguage.googleapis.com/v1beta`.
    /// `interactions` is appended.
    pub endpoint: String,
    /// The transcription model sent with each request, such as
    /// `gemini-transcribe-1`.
    pub model: String,
    /// Sent as the `x-goog-api-key` header.
    pub api_key: Arc<Secret>,
    /// The default language, overridden by a session's language. A BCP-47
    /// code such as `ru-RU`; none means automatic detection.
    pub language: Option<String>,
    /// Smart transcription instead of verbatim: edits and formats text
    /// and applies spoken editing commands, so it may differ from the
    /// actual words spoken. Default: false.
    pub smart: bool,
    /// The limit for one whole request, upload to last byte. Default:
    /// 180 s.
    pub timeout: Duration,
    /// Preliminary WAV size bound: base64 encoding alone must fit the
    /// request limit. The actual JSON body may require a smaller WAV.
    pub(crate) max_upload_bytes: usize,
    /// The largest response body: 8 MiB.
    pub(crate) max_response_bytes: usize,
}

impl GeminiTranscribeConfig {
    /// Settings for `model` on the Gemini API.
    pub fn new(model: impl Into<String>, api_key: impl Into<Arc<Secret>>) -> Self {
        Self {
            endpoint: GEMINI_API.into(),
            model: model.into(),
            api_key: api_key.into(),
            language: None,
            smart: false,
            timeout: Duration::from_secs(180),
            max_upload_bytes: MAX_REQUEST_BYTES / 4 * 3,
            max_response_bytes: 8 * 1024 * 1024,
        }
    }

    /// Sets the API root, such as
    /// `https://generativelanguage.googleapis.com/v1beta`.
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

    /// Turns smart transcription on or off.
    #[must_use]
    pub fn with_smart(mut self, smart: bool) -> Self {
        self.smart = smart;
        self
    }

    /// Sets the request timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

struct Inner {
    config: GeminiTranscribeConfig,
    url: Url,
    client: reqwest::Client,
    runtime: CloudRuntime,
    caps: AsrCapabilities,
}

/// Batch transcription through the Gemini Interactions API.
///
/// - As an [`AsrBackend`], it buffers a whole session and uploads it at
///   the end, as one segment. Word annotations the service returns are
///   not exposed: the segment spans the whole upload, with no word
///   timestamps or speaker labels, and there are no partial results
///   because the whole upload finishes before any text exists.
/// - As an [`OfflineRecognizer`], wrapped in a `VadBackend`, it uploads
///   each detected utterance on its own.
///
/// Audio is sent inline as a 16 kHz PCM16 WAV with `store: false`, so
/// no file is created on the service and the interaction object is not
/// retained there either. A session's hints go out as the custom
/// vocabulary. The entire encoded JSON request is limited to 20 MB
/// (20,000,000 bytes), including audio, model and transcription options.
/// Wrap this backend in a `VadBackend` for longer recordings.
#[derive(Clone)]
pub struct GeminiTranscribe {
    inner: Arc<Inner>,
}

impl GeminiTranscribe {
    /// A backend with `config`, running requests on `runtime`.
    ///
    /// # Errors
    ///
    /// [`SpeechError::InvalidInput`] for a bad endpoint, an empty model
    /// or key, or a zero timeout.
    pub fn new(config: GeminiTranscribeConfig, runtime: CloudRuntime) -> Result<Self, SpeechError> {
        let url = protocol::interactions_endpoint(&config.endpoint)?;
        let invalid = |message: &str| Err(SpeechError::InvalidInput(message.into()));
        if config.model.trim().is_empty() {
            return invalid("the model name is empty");
        }
        if config.api_key.expose().trim().is_empty() {
            return invalid("the API key is empty");
        }
        if config.timeout.is_zero() {
            return invalid("the timeout must be positive");
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .default_headers(api_key_headers(&config.api_key)?)
            .build()
            .map_err(|e| SpeechError::backend(BACKEND, false, e))?;
        let mut caps = AsrCapabilities::new(SampleRate::HZ_16000);
        caps.accepts_language = true;
        caps.accepts_hints = true;
        caps.punctuated = true;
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

    fn check_size(&self, samples: usize) -> Result<(), SpeechError> {
        let bytes = WAV_HEADER.saturating_add(samples.saturating_mul(2));
        if bytes > self.inner.config.max_upload_bytes {
            return Err(SpeechError::InvalidInput(format!(
                "the audio needs a {bytes}-byte upload, over the {}-byte limit",
                self.inner.config.max_upload_bytes
            )));
        }
        Ok(())
    }

    /// Uploads `samples` (16 kHz) and returns the transcript.
    fn upload(
        &self,
        samples: &[f32],
        language: Option<&str>,
        hints: &[String],
    ) -> Result<String, SpeechError> {
        self.check_size(samples.len())?;
        if hints.len() > MAX_HINTS {
            return Err(SpeechError::InvalidInput(format!(
                "at most {MAX_HINTS} hints are accepted, got {}",
                hints.len()
            )));
        }
        let inner = &*self.inner;
        let wav = encode_samples(SampleRate::HZ_16000, samples)?;
        let config = &inner.config;
        let language = language.or(config.language.as_deref());
        let body = protocol::request_body(&config.model, &wav, language, hints, config.smart);
        if body.len() > MAX_REQUEST_BYTES {
            return Err(SpeechError::InvalidInput(format!(
                "the encoded request is {} bytes, over the {MAX_REQUEST_BYTES}-byte limit",
                body.len()
            )));
        }
        let request = inner
            .client
            .post(inner.url.clone())
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body);
        tracing::debug!(
            backend = BACKEND,
            samples = samples.len(),
            "uploading audio"
        );
        let timeout = config.timeout;
        let max_response = config.max_response_bytes;
        inner.runtime.block_on(async move {
            match tokio::time::timeout(timeout, Self::exchange(request, max_response)).await {
                Ok(result) => result,
                Err(_) => Err(SpeechError::backend(BACKEND, true, "the request timed out")),
            }
        })
    }

    async fn exchange(
        request: reqwest::RequestBuilder,
        max_response_bytes: usize,
    ) -> Result<String, SpeechError> {
        let mut response = request.send().await.map_err(|e| transport(BACKEND, &e))?;
        let status = response.status();
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|e| transport(BACKEND, &e))? {
            if body.len().saturating_add(chunk.len()) > max_response_bytes {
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
            body.extend_from_slice(&chunk);
        }
        if !status.is_success() {
            return Err(crate::cloud::gemini::parse_error(
                BACKEND,
                status.as_u16(),
                &body,
            ));
        }
        protocol::parse_text(&body)
    }
}

impl OfflineRecognizer for GeminiTranscribe {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn capabilities(&self) -> &AsrCapabilities {
        &self.inner.caps
    }

    fn recognize(&self, samples: &[f32], opts: &AsrOptions) -> Result<String, SpeechError> {
        self.upload(samples, opts.language.as_deref(), &opts.hints)
    }

    fn check(&self, opts: &AsrOptions) -> Result<(), SpeechError> {
        if opts.hints.len() > MAX_HINTS {
            return Err(SpeechError::InvalidInput(format!(
                "at most {MAX_HINTS} hints are accepted, got {}",
                opts.hints.len()
            )));
        }
        Ok(())
    }
}

impl AsrBackend for GeminiTranscribe {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn capabilities(&self) -> &AsrCapabilities {
        &self.inner.caps
    }

    fn open(&self, opts: &AsrOptions, sink: AsrEvents) -> Result<Box<dyn AsrStream>, SpeechError> {
        self.check(opts)?;
        Ok(Box::new(WholeRecording {
            sink,
            backend: self.clone(),
            language: opts.language.clone(),
            hints: opts.hints.clone(),
            samples: Vec::new(),
        }))
    }
}

impl std::fmt::Debug for GeminiTranscribe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiTranscribe")
            .field("url", &self.inner.url.as_str())
            .field("model", &self.inner.config.model)
            .finish_non_exhaustive()
    }
}

/// Buffers a whole session and uploads it on `finish`.
struct WholeRecording {
    sink: AsrEvents,
    backend: GeminiTranscribe,
    language: Option<String>,
    hints: Vec<String>,
    samples: Vec<f32>,
}

impl AsrStream for WholeRecording {
    fn accept(&mut self, samples: &[f32]) -> Result<(), SpeechError> {
        self.backend
            .check_size(self.samples.len().saturating_add(samples.len()))?;
        self.samples.extend_from_slice(samples);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SpeechError> {
        let samples = std::mem::take(&mut self.samples);
        if samples.is_empty() {
            return Ok(());
        }
        let text = self
            .backend
            .upload(&samples, self.language.as_deref(), &self.hints)?;
        let text = text.trim().to_owned();
        if !text.is_empty() {
            self.sink.send(AsrEvent::Segment(Segment {
                utterance: UtteranceId(0),
                text,
                start: Duration::ZERO,
                end: SampleRate::HZ_16000.duration_of(samples.len() as u64),
            }));
        }
        Ok(())
    }
}
