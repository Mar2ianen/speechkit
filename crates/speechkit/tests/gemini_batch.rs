//! Gemini batch transcription against a local mock server, with no
//! network access.
#![cfg(feature = "gemini")]
#![expect(clippy::unwrap_used, reason = "test helpers fail the calling test")]

use std::{sync::Arc, time::Duration};

use speechkit::cloud::{CloudRuntime, GeminiTranscribe, GeminiTranscribeConfig};
use speechkit::{
    AudioBuffer, SampleRate, Secret, SpeechError,
    asr::{AsrEngine, AsrOptions},
    vad::OfflineRecognizer,
};
use speechkit_testkit::{
    contract::asr::{run_asr_contract, tone},
    secs,
};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_partial_json, header, method, path},
};

/// A mock server on its own runtime, since the backend blocks on its own.
struct Server {
    runtime: tokio::runtime::Runtime,
    mock: MockServer,
}

impl Server {
    fn start() -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let mock = runtime.block_on(MockServer::start());
        Self { runtime, mock }
    }

    fn mount(&self, mock: Mock) {
        self.runtime.block_on(mock.mount(&self.mock));
    }

    fn requests(&self) -> usize {
        self.runtime
            .block_on(self.mock.received_requests())
            .map_or(0, |r| r.len())
    }

    fn url(&self) -> String {
        format!("{}/v1beta", self.mock.uri())
    }
}

fn backend(config: GeminiTranscribeConfig) -> GeminiTranscribe {
    GeminiTranscribe::new(config, CloudRuntime::owned(1).unwrap()).unwrap()
}

fn key() -> Arc<Secret> {
    Arc::new(Secret::new("AIza-test-key"))
}

fn opts() -> AsrOptions {
    AsrOptions::default()
}

fn interactions() -> wiremock::MockBuilder {
    Mock::given(method("POST")).and(path("/v1beta/interactions"))
}

const STEPS_BODY: &str = r#"{"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"hello world"}]}]}"#;

#[test]
fn steps_response_transcribes_a_session() {
    let server = Server::start();
    server.mount(
        interactions()
            .and(header("x-goog-api-key", "AIza-test-key"))
            .and(body_partial_json(serde_json::json!({
                "model": "gemini-transcribe-1",
                "store": false,
            })))
            .respond_with(ResponseTemplate::new(200).set_body_string(STEPS_BODY)),
    );
    let config =
        GeminiTranscribeConfig::new("gemini-transcribe-1", key()).with_endpoint(server.url());
    let engine = AsrEngine::new(backend(config));
    let caps = engine.capabilities();
    assert!(caps.accepts_hints && caps.accepts_language && caps.punctuated);
    assert!(!caps.reports_partials && !caps.reports_activity);
    let session = engine
        .start(
            SampleRate::HZ_16000,
            opts().with_language("en-US"),
            Duration::from_secs(10),
        )
        .unwrap();
    session.push(tone(16_000), secs(10)).unwrap();
    let transcript = session.finish(secs(30)).unwrap();
    assert_eq!(transcript.text(), "hello world");
    assert_eq!(transcript.segments.len(), 1);
    assert_eq!(transcript.duration, Duration::from_secs(1));
}

#[test]
fn output_text_and_silence() {
    let server = Server::start();
    server.mount(
        interactions()
            .respond_with(ResponseTemplate::new(200).set_body_string(r#"{"output_text":"  "}"#)),
    );
    let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
    // Silence is an empty transcript, not an error.
    assert_eq!(
        backend(config).recognize(&tone(1_600), &opts()).unwrap(),
        ""
    );
}

#[test]
fn error_statuses_and_retryability() {
    for (status, retryable) in [(400, false), (401, false), (429, true), (503, true)] {
        let server = Server::start();
        server.mount(
            interactions().respond_with(
                ResponseTemplate::new(status).set_body_string(
                    r#"{"error":{"code":429,"message":"AIza-test-key is wrong","status":"RESOURCE_EXHAUSTED"}}"#,
                ),
            ),
        );
        let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
        let error = backend(config)
            .recognize(&tone(1_600), &opts())
            .unwrap_err();
        assert_eq!(error.retryable(), retryable, "{status}");
        let chain = format!("{error}: {}", std::error::Error::source(&error).unwrap());
        assert!(chain.contains(&status.to_string()), "{chain}");
        assert!(!chain.contains("AIza-test-key"), "{chain}");
    }
}

#[test]
fn malformed_and_textless_bodies_fail() {
    for body in ["nope", "{}", r#"{"status":"failed"}"#] {
        let server = Server::start();
        server.mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string(body)));
        let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
        let error = backend(config)
            .recognize(&tone(1_600), &opts())
            .unwrap_err();
        assert!(!error.retryable(), "{body}: {error}");
    }
}

#[test]
fn oversized_upload_is_rejected_before_sending() {
    let server = Server::start();
    server.mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string("{}")));
    let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
    let backend = backend(config);
    // The upload limit is 24 MiB: 16-bit samples after a 44-byte header.
    let too_long = vec![0.0; 12 * 1024 * 1024];
    let error = backend.recognize(&too_long, &opts()).unwrap_err();
    assert!(matches!(error, SpeechError::InvalidInput(_)), "{error}");
    let engine = AsrEngine::new(backend);
    let audio = AudioBuffer::new(SampleRate::HZ_16000, too_long);
    let failure = engine.transcribe(&audio, opts(), secs(10)).unwrap_err();
    assert!(
        matches!(failure.error, SpeechError::InvalidInput(_)),
        "{}",
        failure.error
    );
    assert_eq!(server.requests(), 0);
}

#[test]
fn too_many_hints_are_rejected_before_sending() {
    let server = Server::start();
    server.mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string("{}")));
    let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
    let backend = backend(config);
    let hints: Vec<String> = (0..1_001).map(|i| i.to_string()).collect();
    let error = backend
        .recognize(
            &tone(160),
            &opts().with_hints(hints.iter().map(String::as_str)),
        )
        .unwrap_err();
    assert!(matches!(error, SpeechError::InvalidInput(_)), "{error}");
    let engine = AsrEngine::new(backend);
    assert!(matches!(
        engine.start(
            SampleRate::HZ_16000,
            opts().with_hints(hints.iter().map(String::as_str)),
            Duration::from_secs(10)
        ),
        Err(SpeechError::InvalidInput(_))
    ));
    assert_eq!(server.requests(), 0);
}

#[test]
fn an_unfinished_status_is_not_a_success() {
    let server = Server::start();
    server.mount(
        interactions().respond_with(ResponseTemplate::new(200).set_body_string(
            r#"{"status":"incomplete","steps":[{"content":[{"type":"text","text":"hi"}]}]}"#,
        )),
    );
    let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
    let error = backend(config)
        .recognize(&tone(1_600), &opts())
        .unwrap_err();
    assert!(!error.retryable(), "{error}");
}

#[test]
fn an_encoded_body_over_the_limit_is_rejected_before_sending() {
    let server = Server::start();
    server.mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string("{}")));
    let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
    // Exactly at the 24 MiB WAV cap, so only the encoded-body check
    // (base64 expands by a third, plus JSON overhead) can reject it.
    let almost = vec![0.0; 12 * 1024 * 1024 - 22];
    let error = backend(config).recognize(&almost, &opts()).unwrap_err();
    assert!(matches!(error, SpeechError::InvalidInput(_)), "{error}");
    assert_eq!(server.requests(), 0);
}

#[test]
fn timeout_is_retryable() {
    let server = Server::start();
    server.mount(
        interactions().respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_secs(5))
                .set_body_string(STEPS_BODY),
        ),
    );
    let config = GeminiTranscribeConfig::new("m", key())
        .with_endpoint(server.url())
        .with_timeout(Duration::from_millis(200));
    let started = std::time::Instant::now();
    let error = backend(config)
        .recognize(&tone(1_600), &opts())
        .unwrap_err();
    assert!(error.retryable(), "{error}");
    assert!(started.elapsed() < Duration::from_secs(4));
}

#[test]
fn invalid_configs() {
    let runtime = CloudRuntime::owned(1).unwrap();
    let bad = [
        GeminiTranscribeConfig::new("m", key()).with_endpoint("ftp://x/v1beta"),
        GeminiTranscribeConfig::new(" ", key()).with_endpoint("http://x/v1beta"),
        GeminiTranscribeConfig::new("m", Arc::new(Secret::new(" ")))
            .with_endpoint("http://x/v1beta"),
        GeminiTranscribeConfig::new("m", key())
            .with_endpoint("http://x/v1beta")
            .with_timeout(Duration::ZERO),
    ];
    for config in bad {
        assert!(GeminiTranscribe::new(config, runtime.clone()).is_err());
    }
}

#[test]
fn contract_suite_offline() {
    let server = Server::start();
    server
        .mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string(STEPS_BODY)));
    let runtime = CloudRuntime::owned(2).unwrap();
    let url = server.url();
    run_asr_contract(|| {
        let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(url.clone());
        let backend = GeminiTranscribe::new(config, runtime.clone()).unwrap();
        AsrEngine::new(backend)
    });
}

/// The live API's steps shape must parse. A tone may transcribe to
/// anything, even nothing, so only success is checked.
#[test]
#[ignore = "needs GEMINI_API_KEY and network"]
fn live_gemini_batch() {
    let Some(key) = std::env::var("GEMINI_API_KEY")
        .ok()
        .filter(|k| !k.is_empty())
    else {
        return;
    };
    let config = GeminiTranscribeConfig::new("gemini-transcribe-1", Arc::new(Secret::new(key)));
    let result = backend(config).recognize(&tone(32_000), &opts());
    assert!(result.is_ok(), "{result:?}");
}
