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
fn completed_stateless_interaction_without_output_is_silence() {
    let server = Server::start();
    server.mount(
        interactions().respond_with(ResponseTemplate::new(200).set_body_json(
            serde_json::json!({"object":"interaction","status":"completed",
            "model":"gemini-transcribe-1","usage":{"total_input_tokens":9}}),
        )),
    );
    let config =
        GeminiTranscribeConfig::new("gemini-transcribe-1", key()).with_endpoint(server.url());
    let engine = AsrEngine::new(backend(config));
    let session = engine
        .start(SampleRate::HZ_16000, opts(), secs(10))
        .unwrap();
    session.push(tone(16_000), secs(10)).unwrap();
    let transcript = session.finish(secs(30)).unwrap();
    assert!(transcript.segments.is_empty());
    assert_eq!(transcript.duration, Duration::from_secs(1));
}

#[test]
fn wordless_utterance_does_not_end_the_session() {
    let server = Server::start();
    server.mount(
        interactions()
            .respond_with(ResponseTemplate::new(200).set_body_string(STEPS_BODY))
            .up_to_n_times(1),
    );
    server.mount(
        interactions().respond_with(
            ResponseTemplate::new(200)
                .set_body_string(r#"{"status":"completed","steps":[{"type":"model_output"}]}"#),
        ),
    );
    let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
    let vad = speechkit::vad::EnergyVad::new(speechkit::vad::EnergyVadConfig::default());
    let engine = AsrEngine::new(speechkit::vad::VadBackend::new(backend(config), vad).unwrap());
    let session = engine
        .start(SampleRate::HZ_16000, opts(), secs(10))
        .unwrap();
    for _ in 0..2 {
        session.push(tone(16_000), secs(10)).unwrap();
        session.push(vec![0.0; 16_000], secs(10)).unwrap();
    }
    let transcript = session.finish(secs(30)).unwrap();
    assert_eq!(server.requests(), 2);
    assert_eq!(transcript.text(), "hello world");
}

#[test]
fn input_and_sdk_text_are_not_part_of_the_transcript() {
    let server = Server::start();
    server.mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string(
        r#"{"output_text":"not raw output","steps":[{"type":"user_input"},{"type":"tool_output","content":null},{"content":[{"type":"text","text":"legacy"}]},{"type":"model_output","content":[{"type":"metadata","nested":{"type":"text","text":"metadata"}},{"type":"text","text":"words","annotations":null}]}]}"#)));
    let config = GeminiTranscribeConfig::new("m", key()).with_endpoint(server.url());
    assert_eq!(
        backend(config).recognize(&tone(1_600), &opts()).unwrap(),
        "words"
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
fn malformed_and_unsupported_envelopes_fail() {
    for body in [
        "nope",
        "{}",
        r#"{"status":"failed"}"#,
        r#"{"status":false,"steps":[]}"#,
        r#"{"status":null,"steps":[]}"#,
        r#"{"output_text":"unsupported"}"#,
        r#"{"steps":null}"#,
        r#"{"steps":[{"type":"model_output","content":null}]}"#,
        r#"{"steps":[{"type":"model_output","content":[{"type":"text","text":null}]}]}"#,
        r#"{"steps":[{"type":"model_output","content":[{"type":"text","text":"valid"},{"type":"text"}]}]}"#,
    ] {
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
    // Even without the JSON envelope, 15 MB of WAV reaches the
    // 20 MB base64 limit. The 44-byte WAV header pushes this over.
    let too_long = vec![0.0; 7_500_000];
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
    // Exactly at the preliminary WAV cap, so only the encoded-body
    // check (20 MB of base64 plus JSON) can reject it.
    let almost = vec![0.0; 7_500_000 - 22];
    let error = backend(config).recognize(&almost, &opts()).unwrap_err();
    assert!(matches!(error, SpeechError::InvalidInput(_)), "{error}");
    assert_eq!(server.requests(), 0);
}

#[test]
fn the_whole_json_body_limit_includes_transcription_options() {
    const LIMIT: usize = 20_000_000;
    let server = Server::start();
    server.mount(
        interactions()
            .and(header("content-length", "20000000"))
            .respond_with(ResponseTemplate::new(200).set_body_string(STEPS_BODY)),
    );
    let model = "m\"\\é";
    let hint = "word\"\\é";
    let envelope = serde_json::json!({
        "model": model,
        "store": false,
        "input": [{"type": "audio", "data": "", "mime_type": "audio/wav"}],
        "generation_config": {"transcription_config": {
            "language_codes": ["en"],
            "custom_vocabulary": [hint],
            "mode": "smart",
        }},
    });
    let overhead = envelope.to_string().len();
    // Independently account for the 44-byte PCM16 header and padded
    // base64. Add a few ASCII bytes to the hint to reach the exact limit.
    let samples = ((LIMIT - overhead) / 4 * 3 - 44) / 2;
    let encoded = (44 + 2 * samples).div_ceil(3) * 4;
    let at_limit = format!("{hint}{}", "x".repeat(LIMIT - overhead - encoded));
    let over_limit = format!("{at_limit}x");
    let config = GeminiTranscribeConfig::new(model, key())
        .with_endpoint(server.url())
        .with_language("en")
        .with_smart(true);
    let backend = backend(config);
    let audio = vec![0.0; samples];
    let result = backend.recognize(&audio, &opts().with_hints([at_limit.as_str()]));
    assert_eq!(result.unwrap(), "hello world");
    assert_eq!(server.requests(), 1);
    let error = backend
        .recognize(&audio, &opts().with_hints([over_limit.as_str()]))
        .unwrap_err();
    assert!(matches!(error, SpeechError::InvalidInput(_)), "{error}");
    assert_eq!(server.requests(), 1, "over-limit request must not be sent");
}

#[test]
fn a_primary_language_code_is_forwarded_without_a_region() {
    let server = Server::start();
    server.mount(
        interactions()
            .and(body_partial_json(serde_json::json!({
                "generation_config": {"transcription_config": {"language_codes": ["en"]}}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_string(STEPS_BODY)),
    );
    let config = GeminiTranscribeConfig::new("m", key())
        .with_endpoint(server.url())
        .with_language("ru-RU");
    let text = backend(config)
        .recognize(&tone(160), &opts().with_language("en"))
        .unwrap();
    assert_eq!(text, "hello world");
    assert_eq!(server.requests(), 1);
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
    // These tests are ignored by default. Explicit selection must never
    // report success without exercising the service.
    let key = std::env::var("GEMINI_API_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .expect("explicit Gemini real-service test requires GEMINI_API_KEY");
    let config = GeminiTranscribeConfig::new("gemini-transcribe-1", Arc::new(Secret::new(key)));
    let result = backend(config).recognize(&tone(32_000), &opts());
    assert!(result.is_ok(), "{result:?}");
}
