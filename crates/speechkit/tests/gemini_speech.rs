//! Gemini speech synthesis against a local mock server, with no
//! network access.
#![cfg(feature = "gemini")]
#![expect(clippy::unwrap_used, reason = "test helpers fail the calling test")]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use base64::Engine as _;
use speechkit::cloud::{CloudRuntime, GeminiSpeech, GeminiSpeechConfig};
use speechkit::{
    SampleRate, Secret, SpeechError,
    tts::{TtsEngine, TtsOptions},
};
use speechkit_testkit::{contract::tts::run_tts_contract, secs};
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

    fn url(&self) -> String {
        format!("{}/v1beta", self.mock.uri())
    }
}

/// `seconds` of a 440 Hz tone at 24 kHz, as PCM16 bytes.
fn pcm(seconds: f32) -> Vec<u8> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "short, positive durations"
    )]
    let frames = (24_000.0 * seconds) as usize;
    (0..frames)
        .flat_map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "small indices")]
            let t = i as f32 / 24_000.0;
            #[expect(clippy::cast_possible_truncation, reason = "amplitude is bounded")]
            let value = ((t * 440.0 * std::f32::consts::TAU).sin() * 8_000.0) as i16;
            value.to_le_bytes()
        })
        .collect()
}

/// An Interactions response carrying `seconds` of PCM16 audio.
fn audio_body(seconds: f32) -> String {
    let data = base64::engine::general_purpose::STANDARD.encode(pcm(seconds));
    format!(
        r#"{{"status":"completed","steps":[{{"type":"model_output","content":[{{"type":"audio","data":"{data}"}}]}}]}}"#
    )
}

fn engine(url: &str) -> TtsEngine {
    let config =
        GeminiSpeechConfig::new("gemini-3.8-flash-tts", Arc::new(Secret::new("AIza-test")))
            .with_endpoint(url);
    let backend = GeminiSpeech::new(config, CloudRuntime::owned(1).unwrap()).unwrap();
    TtsEngine::new(backend)
}

fn interactions() -> wiremock::MockBuilder {
    Mock::given(method("POST")).and(path("/v1beta/interactions"))
}

#[test]
fn contract_suite_offline() {
    let server = Server::start();
    server.mount(
        interactions().respond_with(ResponseTemplate::new(200).set_body_string(audio_body(0.2))),
    );
    let url = server.url();
    run_tts_contract(|| engine(&url));
}

#[test]
fn sends_the_request_and_decodes_the_audio() {
    let server = Server::start();
    server.mount(
        interactions()
            .and(header("x-goog-api-key", "AIza-test"))
            .and(body_partial_json(serde_json::json!({
                "model": "gemini-3.8-flash-tts",
                "store": false,
                "response_format": {"type": "audio", "mime_type": "audio/l16", "sample_rate": 24000},
                "generation_config": {"speech_config": [{"voice": "Kore"}]},
            })))
            .respond_with(ResponseTemplate::new(200).set_body_string(audio_body(0.5))),
    );
    let audio = engine(&server.url())
        .synthesize("Hello there.", TtsOptions::default(), secs(60))
        .unwrap();
    assert_eq!(audio.sample_rate, SampleRate::HZ_24000);
    assert_eq!(audio.samples.len(), 12_000);
    assert!(audio.samples.iter().all(|s| s.is_finite()));
}

#[test]
fn alnilam_is_a_documented_prebuilt_voice() {
    let server = Server::start();
    server.mount(
        interactions()
            .and(body_partial_json(serde_json::json!({
                "generation_config": {"speech_config": [{"voice": "Alnilam"}]},
            })))
            .respond_with(ResponseTemplate::new(200).set_body_string(audio_body(0.2))),
    );
    let engine = engine(&server.url());
    assert_eq!(engine.voices().len(), 30);
    assert_eq!(engine.voices()[0].id, "Kore");
    assert_eq!(
        engine
            .voices()
            .iter()
            .filter(|voice| voice.id == "Alnilam")
            .count(),
        1
    );
    let audio = engine
        .synthesize(
            "Hello.",
            TtsOptions::default().with_voice("Alnilam"),
            secs(30),
        )
        .unwrap();
    assert!(!audio.samples.is_empty());
}

/// The error and its source, as one line.
fn detail(error: &SpeechError) -> String {
    match std::error::Error::source(error) {
        Some(source) => format!("{error}: {source}"),
        None => error.to_string(),
    }
}

fn failure(status: u16, body: &str) -> SpeechError {
    let server = Server::start();
    server.mount(
        interactions().respond_with(ResponseTemplate::new(status).set_body_string(body.to_owned())),
    );
    engine(&server.url())
        .synthesize("Hello.", TtsOptions::default(), secs(30))
        .unwrap_err()
        .error
}

#[test]
fn errors_carry_status_and_retryability() {
    let limited = failure(
        429,
        r#"{"error":{"code":429,"message":"AIza-test quota","status":"RESOURCE_EXHAUSTED"}}"#,
    );
    assert!(limited.retryable(), "{limited}");
    let text = detail(&limited);
    assert!(
        text.contains("gemini-speech") && text.contains("429"),
        "{text}"
    );
    assert!(!text.contains("AIza-test"), "{text}");
    let bad = failure(400, r#"{"error":{"code":400,"status":"INVALID_ARGUMENT"}}"#);
    assert!(!bad.retryable(), "{bad}");
    let server_error = failure(503, "overloaded");
    assert!(server_error.retryable());
}

#[test]
fn a_response_without_audio_fails_the_session() {
    let failure = failure(200, r#"{"status":"completed","steps":[]}"#);
    let text = detail(&failure);
    assert!(text.contains("no audio"), "{text}");
    assert!(!failure.retryable());
}

#[test]
fn input_and_metadata_audio_are_not_synthesis_output() {
    for body in [
        r#"{"steps":[{"type":"user_input","content":[{"type":"audio","data":"AAA="}]}]}"#,
        r#"{"steps":[{"content":[{"type":"audio","data":"AAA="}]}]}"#,
        r#"{"steps":[{"type":"model_output","content":[{"type":"metadata","nested":{"type":"audio","data":"AAA="}}]}]}"#,
    ] {
        let error = failure(200, body);
        assert!(detail(&error).contains("no audio"));
        assert!(!error.retryable());
    }
    for body in [
        r#"{"status":false,"steps":[{"type":"model_output","content":[{"type":"audio","data":"AAA="}]}]}"#,
        r#"{"status":null,"steps":[{"type":"model_output","content":[{"type":"audio","data":"AAA="}]}]}"#,
    ] {
        assert!(!failure(200, body).retryable());
    }
    let server = Server::start();
    let expected = pcm(0.2);
    let data = base64::engine::general_purpose::STANDARD.encode(&expected);
    server.mount(
        interactions().respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "steps":[
                {"type":"user_input"},
                {"type":"tool_output","content":[null]},
                {"type":"system_input","content":[{"type":"audio","data":"!!","uri":false}]},
                {"type":"model_output","content":[
                    {"type":"metadata","nested":{"type":"audio","data":"AAA="}},
                    {"type":"text","text":null,"annotations":null},
                    {"type":"audio","data":data}
                ]}
            ]
        }))),
    );
    let audio = engine(&server.url())
        .synthesize("Hello.", TtsOptions::default(), secs(30))
        .unwrap();
    assert_eq!(audio.samples.len(), expected.len() / 2);
}

#[test]
fn audio_in_another_format_is_rejected() {
    for format in [
        r#""sample_rate":48000"#,
        r#""channels":2"#,
        r#""mime_type":"audio/mp3""#,
        r#""sample_rate":"24000""#,
        r#""channels":null"#,
        r#""mime_type":null"#,
    ] {
        let body =
            audio_body(0.2).replace(r#""type":"audio""#, &format!(r#""type":"audio",{format}"#));
        let server = Server::start();
        server.mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string(body)));
        let error = engine(&server.url())
            .synthesize("Hello.", TtsOptions::default(), secs(30))
            .unwrap_err();
        assert!(!error.error.retryable(), "accepted or retried {format}");
    }
}

#[test]
fn requested_nondefault_rate_accepts_matching_metadata() {
    let server = Server::start();
    let body = audio_body(0.2).replace(
        r#""type":"audio""#,
        r#""type":"audio","sample_rate":16000,"channels":1,"mime_type":"audio/l16""#,
    );
    server.mount(interactions().and(wiremock::matchers::body_partial_json(serde_json::json!({"response_format":{"type":"audio","mime_type":"audio/l16","sample_rate":16000}})))
        .respond_with(ResponseTemplate::new(200).set_body_string(body)));
    let config =
        GeminiSpeechConfig::new("gemini-3.8-flash-tts", Arc::new(Secret::new("AIza-test")))
            .with_endpoint(server.url())
            .with_sample_rate(SampleRate::HZ_16000);
    let engine =
        TtsEngine::new(GeminiSpeech::new(config, CloudRuntime::owned(1).unwrap()).unwrap());
    let audio = engine
        .synthesize("Hello.", TtsOptions::default(), secs(30))
        .unwrap();
    assert_eq!(audio.sample_rate, SampleRate::HZ_16000);
    assert_eq!(audio.samples.len(), pcm(0.2).len() / 2);
}

#[test]
fn empty_decoded_audio_fails_the_session() {
    for body in [
        r#"{"status":"completed","steps":[{"type":"model_output","content":[{"type":"audio","data":""}]}]}"#,
        r#"{"steps":[{"type":"model_output","content":[{"type":"audio","data":""},{"type":"audio","data":""}]}]}"#,
    ] {
        let error = failure(200, body);
        let text = detail(&error);
        assert!(text.contains("no audio"), "{text}");
        assert!(!error.retryable());
    }
}

#[test]
fn empty_audio_blocks_do_not_discard_nonempty_audio() {
    let server = Server::start();
    let expected = pcm(0.2);
    let data = base64::engine::general_purpose::STANDARD.encode(&expected);
    server.mount(
        interactions().respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "status": "completed",
            "steps": [{"type":"model_output","content": [
                {"type": "audio", "data": ""},
                {"type": "audio", "data": data},
                {"type": "audio", "data": ""},
            ]}],
        }))),
    );
    let audio = engine(&server.url())
        .synthesize("Hello.", TtsOptions::default(), secs(30))
        .unwrap();
    assert_eq!(audio.samples.len(), expected.len() / 2);
}

#[test]
fn an_audio_block_without_data_fails_the_session_without_panicking() {
    let error = failure(
        200,
        r#"{"status":"completed","steps":[{"type":"model_output","content":[{"type":"audio"}]}]}"#,
    );
    let text = detail(&error);
    assert!(
        text.contains("audio block has neither data nor URI"),
        "{text}"
    );
    assert!(!error.retryable());
}

#[test]
fn a_uri_only_model_output_cannot_replace_inline_audio() {
    let error = failure(
        200,
        r#"{"status":"completed","steps":[{"type":"model_output","content":[{"type":"audio","uri":"http://127.0.0.1:9/no-inline"}]}]}"#,
    );
    let text = detail(&error);
    assert!(text.contains("response audio is not base64"), "{text}");
    assert!(!error.retryable());
}

/// Send five real HTTP body chunks through a loopback connection, with
/// a gap shorter than the request timeout but a total longer than it.
fn delayed_audio_response() -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/v1beta", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    let thread = thread::spawn(move || {
        let until = Instant::now() + Duration::from_secs(5);
        let stream = loop {
            let result = listener.accept();
            if result
                .as_ref()
                .is_err_and(|error| error.kind() == std::io::ErrorKind::WouldBlock)
            {
                assert!(Instant::now() < until, "the loopback request never arrived");
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            break result.expect("could not accept the loopback request").0;
        };
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(stream);
        let mut content_length = None;
        loop {
            let mut line = String::new();
            assert!(reader.read_line(&mut line).unwrap() > 0);
            if line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                content_length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
        let mut request_body = vec![0; content_length.unwrap()];
        reader.read_exact(&mut request_body).unwrap();
        let mut stream = reader.into_inner();
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let body = audio_body(0.2);
        // 5 * 250ms = 1.25s, with wide individual-gap margin below 800ms.
        for chunk in body.as_bytes().chunks(body.len().div_ceil(5)) {
            thread::sleep(Duration::from_millis(250));
            let size = format!("{:x}\r\n", chunk.len());
            if stream.write_all(size.as_bytes()).is_err()
                || stream.write_all(chunk).is_err()
                || stream.write_all(b"\r\n").is_err()
            {
                // A correctly timed-out client may close while we send.
                return;
            }
        }
        let _ = stream.write_all(b"0\r\n\r\n");
    });
    (endpoint, thread)
}

#[test]
fn timeout_bounds_the_complete_http_response_not_each_chunk() {
    // The same delayed, valid response must succeed with a larger total
    // budget; an ordinary network/format error cannot satisfy the test.
    for (timeout, expected_success) in [
        (Duration::from_secs(4), true),
        (Duration::from_millis(800), false),
    ] {
        let (endpoint, server) = delayed_audio_response();
        let config = GeminiSpeechConfig::new("tts-1", Arc::new(Secret::new("AIza-test")))
            .with_endpoint(endpoint)
            .with_timeout(timeout);
        let backend = GeminiSpeech::new(config, CloudRuntime::owned(1).unwrap()).unwrap();
        let result = TtsEngine::new(backend).synthesize("Hello.", TtsOptions::default(), secs(10));
        server.join().unwrap();
        if expected_success {
            assert_eq!(result.unwrap().samples.len(), pcm(0.2).len() / 2);
        } else {
            let failure = result.unwrap_err();
            let text = detail(&failure.error);
            assert!(failure.error.retryable(), "{text}");
            assert!(text.contains("the request timed out"), "{text}");
            assert_eq!(failure.duration, Duration::ZERO);
        }
    }
}

#[test]
fn an_unfinished_status_fails_the_session() {
    let failure = failure(200, r#"{"status":"incomplete","steps":[]}"#);
    assert!(!failure.retryable(), "{failure}");
}

#[test]
fn half_a_sample_fails_the_session() {
    let odd = base64::engine::general_purpose::STANDARD.encode(vec![0_u8; 101]);
    let body = format!(
        r#"{{"steps":[{{"type":"model_output","content":[{{"type":"audio","data":"{odd}"}}]}}]}}"#
    );
    let server = Server::start();
    server.mount(interactions().respond_with(ResponseTemplate::new(200).set_body_string(body)));
    let failure = engine(&server.url())
        .synthesize("Hello.", TtsOptions::default(), secs(30))
        .unwrap_err();
    let text = detail(&failure.error);
    assert!(text.contains("middle of a sample"), "{text}");
    assert_eq!(
        failure.duration,
        speechkit::SampleRate::HZ_24000.duration_of(50)
    );
}

#[test]
fn unknown_voices_and_speeds_are_rejected_before_a_request() {
    let engine = engine("http://127.0.0.1:9/v1beta");
    assert!(matches!(
        engine.start(
            TtsOptions::default().with_voice("robot"),
            Duration::from_secs(10)
        ),
        Err(SpeechError::InvalidInput(_))
    ));
    // The service has no speed control.
    assert!(matches!(
        engine.start(
            TtsOptions::default().with_speed(1.5),
            Duration::from_secs(10)
        ),
        Err(SpeechError::Unsupported(_))
    ));
    assert!(!engine.capabilities().streams_audio);
    assert!(engine.capabilities().speed.is_none());
}

#[test]
fn bad_settings_are_rejected() {
    let runtime = CloudRuntime::owned(1).unwrap();
    let key = || Arc::new(Secret::new("AIza-test"));
    let config = |url: &str| GeminiSpeechConfig::new("tts-1", key()).with_endpoint(url);
    assert!(GeminiSpeech::new(config("not a url"), runtime.clone()).is_err());
    assert!(
        GeminiSpeech::new(
            config("http://h/v1beta").with_voices(Vec::new()),
            runtime.clone()
        )
        .is_err()
    );
    assert!(
        GeminiSpeech::new(
            GeminiSpeechConfig::new(" ", key()).with_endpoint("http://h/v1beta"),
            runtime.clone()
        )
        .is_err()
    );
    assert!(
        GeminiSpeech::new(
            GeminiSpeechConfig::new("tts-1", Arc::new(Secret::new(" ")))
                .with_endpoint("http://h/v1beta"),
            runtime
        )
        .is_err()
    );
}

#[test]
#[ignore = "needs GEMINI_API_KEY and network"]
fn live_gemini_speech() {
    // These tests are ignored by default. Explicit selection must never
    // report success without exercising the service.
    let key = std::env::var("GEMINI_API_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .expect("explicit Gemini real-service test requires GEMINI_API_KEY");
    let config = GeminiSpeechConfig::new("gemini-3.8-flash-tts", Arc::new(Secret::new(key)));
    let backend = GeminiSpeech::new(config, CloudRuntime::owned(1).unwrap()).unwrap();
    let audio = TtsEngine::new(backend)
        .synthesize("Hello from speechkit.", TtsOptions::default(), secs(60))
        .unwrap();
    assert!(
        audio.samples.len() > 12_000,
        "{} samples",
        audio.samples.len()
    );
}
