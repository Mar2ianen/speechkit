//! Gemini HTTP credentials are redacted from errors and tracing output.
#![cfg(feature = "gemini")]
#![expect(clippy::unwrap_used, reason = "test helpers fail the calling test")]

use std::{
    io::Write,
    sync::{Arc, Mutex},
    time::Duration,
};

use speechkit::cloud::{
    CloudRuntime, GeminiSpeech, GeminiSpeechConfig, GeminiTranscribe, GeminiTranscribeConfig,
};
use speechkit::{
    Secret, SpeechError,
    asr::AsrOptions,
    tts::{TtsEngine, TtsOptions},
    vad::OfflineRecognizer,
};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path},
};

const SYNTHETIC_KEY: &str = "AIza-synthetic-gemini-key";

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn check_error(error: &SpeechError, expected: &str, retryable: bool) {
    let source = std::error::Error::source(error).unwrap();
    let detail = format!("{error}: {source}");
    assert!(detail.contains(expected), "{detail}");
    assert_eq!(error.retryable(), retryable, "{detail}");
    assert!(!detail.contains(SYNTHETIC_KEY), "{detail}");
    tracing::error!(%error, debug_error = ?error, %source, "failed");
}

#[test]
fn secret_is_never_logged_by_either_http_backend() {
    let captured = Captured::default();
    let writer = captured.clone();
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish(),
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();

    // A non-success error object, an ordinary recognized error, and a
    // malformed successful HTTP response must all avoid echoing credentials.
    for (status, body, expected, retryable) in [
        (
            401,
            serde_json::json!({
                "error": {
                    "message": SYNTHETIC_KEY,
                    "status": SYNTHETIC_KEY,
                    "code": SYNTHETIC_KEY,
                    "type": SYNTHETIC_KEY,
                }
            }),
            "HTTP 401",
            false,
        ),
        (
            429,
            serde_json::json!({
                "error": {
                    "message": SYNTHETIC_KEY,
                    "status": "RESOURCE_EXHAUSTED",
                    "code": "too_many_requests",
                    "type": SYNTHETIC_KEY,
                }
            }),
            "HTTP 429 status=RESOURCE_EXHAUSTED code=too_many_requests",
            true,
        ),
        (
            200,
            serde_json::json!({"status": SYNTHETIC_KEY}),
            "the response has an unknown status",
            false,
        ),
    ] {
        let server = runtime.block_on(MockServer::start());
        runtime.block_on(
            Mock::given(method("POST"))
                .and(path("/v1beta/interactions"))
                .and(header("x-goog-api-key", SYNTHETIC_KEY))
                .respond_with(ResponseTemplate::new(status).set_body_json(body))
                .mount(&server),
        );
        let url = format!("{}/v1beta", server.uri());
        let config =
            GeminiTranscribeConfig::new("transcribe", Arc::new(Secret::new(SYNTHETIC_KEY)))
                .with_endpoint(&url);
        tracing::info!(?config, "configured transcription");
        let backend = GeminiTranscribe::new(config, CloudRuntime::owned(1).unwrap()).unwrap();
        tracing::info!(?backend, "built transcription");
        let error = backend
            .recognize(&[0.0; 1_600], &AsrOptions::default())
            .unwrap_err();
        check_error(&error, expected, retryable);

        let config = GeminiSpeechConfig::new("speech", Arc::new(Secret::new(SYNTHETIC_KEY)))
            .with_endpoint(&url);
        tracing::info!(?config, "configured synthesis");
        let backend = GeminiSpeech::new(config, CloudRuntime::owned(1).unwrap()).unwrap();
        tracing::info!(?backend, "built synthesis");
        let failure = TtsEngine::new(backend)
            .synthesize("Hello.", TtsOptions::default(), Duration::from_secs(30))
            .unwrap_err();
        check_error(&failure.error, expected, retryable);
        assert_eq!(
            runtime.block_on(server.received_requests()).unwrap().len(),
            2
        );
    }

    let logs = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
    assert!(logs.contains("uploading audio"), "{logs}");
    assert!(logs.contains("requesting speech"), "{logs}");
    assert!(logs.contains("Secret(***)"), "{logs}");
    assert!(logs.contains("code=too_many_requests"), "{logs}");
    assert!(!logs.contains(SYNTHETIC_KEY), "{logs}");
}
