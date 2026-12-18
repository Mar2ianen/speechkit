//! Gemini live transcription against a local replay server, plus
//! named ignored tests for questions only a real key can answer.
#![cfg(feature = "gemini")]
#![expect(clippy::unwrap_used, reason = "test helpers fail the calling test")]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use speechkit::cloud::{CloudRuntime, GeminiLiveTranscribe, GeminiLiveTranscribeConfig};
use speechkit::{
    Secret, SpeechError,
    asr::{AsrBackend, AsrEngine, AsrEvent, AsrOptions, AsrUpdate},
};
use speechkit_testkit::{
    asr::Collected,
    contract::asr::{check_activity, options, run_asr_contract, tone},
    eventually, secs,
};
use tokio_tungstenite::tungstenite::Message;

/// What the replay server does besides the happy path.
#[derive(Clone, Copy)]
enum Mode {
    Normal,
    /// Answers every audio message with an error.
    Fail,
    /// Drops the connection after the first audio message.
    Drop,
    /// Warns with `goAway` after the first audio message.
    GoAway,
}

/// Emulates the Live protocol: confirms the setup, sends an interim
/// hypothesis per audio chunk, and finalizes the speech in flight with
/// a final transcript and a turn completion when the stream ends.
async fn session(stream: tokio::net::TcpStream, mode: Mode, closed: Arc<AtomicUsize>) {
    serve_session(stream, mode).await;
    closed.fetch_add(1, Ordering::SeqCst);
}

#[expect(
    clippy::result_large_err,
    reason = "tungstenite's handshake callback fixes the error type to an HTTP response"
)]
async fn serve_session(stream: tokio::net::TcpStream, mode: Mode) {
    let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(
        stream,
        |request: &tokio_tungstenite::tungstenite::handshake::server::Request, response| {
            let uri = request.uri().to_string();
            assert!(
                uri.contains("key=AIza-test"),
                "the key must ride the handshake URL, never a header: {uri}"
            );
            Ok(response)
        },
    )
    .await
    else {
        return;
    };
    let mut pending = false;
    let mut warned = false;
    while let Some(Ok(message)) = ws.next().await {
        let Message::Text(text) = message else {
            continue;
        };
        let request: Value = serde_json::from_str(&text).unwrap();
        let mut replies = Vec::new();
        if request.get("setup").is_some() {
            assert_eq!(request["setup"]["model"], "models/gemini-transcribe-live-1");
            assert_eq!(
                request["setup"]["generationConfig"]["responseModalities"],
                json!(["TEXT"])
            );
            replies.push(json!({"setupComplete": {}}));
        } else if let Some(audio) = request["realtimeInput"]["audio"].as_object() {
            assert_eq!(audio["mimeType"], "audio/pcm;rate=16000");
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(audio["data"].as_str().unwrap())
                .unwrap();
            assert!(!decoded.is_empty() && decoded.len() % 2 == 0);
            match mode {
                Mode::Fail => replies.push(json!({
                    "error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}
                })),
                Mode::Drop => return,
                Mode::GoAway if !warned => {
                    warned = true;
                    replies.push(json!({"goAway": {"timeLeft": "5s"}}));
                    replies.push(json!({
                        "serverContent": {"interimInputTranscription": {"text": "hello"}}
                    }));
                    pending = true;
                }
                Mode::Normal | Mode::GoAway => {
                    replies.push(json!({
                        "serverContent": {"interimInputTranscription": {"text": "hello"}}
                    }));
                    pending = true;
                }
            }
        } else if request["realtimeInput"]["audioStreamEnd"].as_bool() == Some(true) {
            if pending {
                replies.push(json!({
                    "serverContent": {
                        "inputTranscription": {"text": "hello world"},
                        "turnComplete": true,
                    }
                }));
                pending = false;
            } else {
                replies.push(json!({"serverContent": {"turnComplete": true}}));
            }
        }
        for reply in replies {
            if ws
                .send(Message::Text(reply.to_string().into()))
                .await
                .is_err()
            {
                return;
            }
        }
    }
}

struct Server {
    _runtime: tokio::runtime::Runtime,
    url: String,
    /// Connections the server has seen end.
    closed: Arc<AtomicUsize>,
}

fn server(mode: Mode) -> Server {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let url = format!(
        "ws://{}/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        listener.local_addr().unwrap()
    );
    let closed = Arc::new(AtomicUsize::new(0));
    runtime.spawn({
        let closed = closed.clone();
        async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(session(stream, mode, closed.clone()));
            }
        }
    });
    Server {
        _runtime: runtime,
        url,
        closed,
    }
}

fn config(url: &str) -> GeminiLiveTranscribeConfig {
    GeminiLiveTranscribeConfig::new(
        "gemini-transcribe-live-1",
        Arc::new(Secret::new("AIza-test")),
    )
    .with_endpoint(url)
    .with_timeout(Duration::from_secs(10))
}

fn engine(url: &str, runtime: &CloudRuntime) -> AsrEngine {
    let backend = GeminiLiveTranscribe::new(config(url), runtime.clone()).unwrap();
    AsrEngine::new(backend)
}

/// Streams `audio` through a session at 16 kHz in 100 ms blocks, half
/// as fast as real time, and collects its events.
fn events_of(backend: &dyn AsrBackend, audio: &[f32]) -> Vec<AsrEvent> {
    let sent = Collected::default();
    let mut stream = backend.open(&options(), sent.events()).unwrap();
    for chunk in audio.chunks(1_600) {
        stream.accept(chunk).unwrap();
        // Let the reader task deliver the server's replies, so a
        // reconnect the server asks for lands before the next chunk.
        std::thread::sleep(Duration::from_millis(50));
    }
    stream.finish().unwrap();
    drop(stream);
    sent.take()
}

fn segments(events: &[AsrEvent]) -> Vec<(u64, String)> {
    events
        .iter()
        .filter_map(|event| match event {
            AsrEvent::Segment(s) => Some((s.utterance.0, s.text.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn interim_partials_then_a_final_segment() {
    let server = server(Mode::Normal);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    let caps = backend.capabilities();
    assert!(caps.reports_partials && caps.accepts_hints && caps.accepts_language);
    // The service reports no speech activity and no timestamps.
    assert!(!caps.reports_activity);
    let events = events_of(&backend, &tone(16_000));
    check_activity(&events);
    let partials: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            AsrEvent::Partial(p) => Some(p.text.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        !partials.is_empty() && partials.iter().all(|p| *p == "hello"),
        "{partials:?}"
    );
    assert_eq!(segments(&events), [(0, "hello world".to_owned())]);
    let segment = events
        .iter()
        .find_map(|event| match event {
            AsrEvent::Segment(s) => Some(s),
            _ => None,
        })
        .unwrap();
    assert_eq!(segment.start, Duration::ZERO);
    assert_eq!(segment.end, Duration::from_secs(1));
}

#[test]
fn activity_options_are_unsupported() {
    let server = server(Mode::Normal);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    for opts in [
        AsrOptions::default().with_turn_end(Duration::from_secs(1)),
        AsrOptions::default().with_end_after_silence(Duration::from_secs(1)),
        AsrOptions::default().with_no_speech_timeout(Duration::from_secs(1)),
    ] {
        assert!(matches!(
            engine.start(
                speechkit::SampleRate::HZ_16000,
                opts,
                Duration::from_secs(10)
            ),
            Err(SpeechError::Unsupported(_))
        ));
    }
}

#[test]
fn events_arrive_while_the_session_is_idle() {
    let server = server(Mode::Normal);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(10))
        .unwrap();
    let mut updates = session.updates();
    session.push(tone(1_600), secs(10)).unwrap();
    // No more audio: the interim hypothesis still arrives.
    loop {
        match updates.recv(secs(10)).unwrap() {
            AsrUpdate::Partial(partial) => {
                assert_eq!(partial.text, "hello");
                break;
            }
            AsrUpdate::Closed(result) => panic!("closed early: {result:?}"),
            _ => {}
        }
    }
    drop(session);
}

#[test]
fn a_go_away_reconnects_and_splits_the_speech_in_flight() {
    let server = server(Mode::GoAway);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    // Two chunks: the warning lands after the first, so the reconnect
    // splits the utterance; the second chunk is finalized at the end.
    let events = events_of(&backend, &tone(3_200));
    check_activity(&events);
    assert_eq!(
        segments(&events),
        [(0, "hello".to_owned()), (1, "hello world".to_owned())],
        "{events:#?}"
    );
    assert!(
        eventually(Duration::from_secs(5), || server
            .closed
            .load(Ordering::SeqCst)
            >= 1),
        "{} connections closed",
        server.closed.load(Ordering::SeqCst)
    );
}

#[test]
fn a_dropped_connection_fails_the_idle_session() {
    let server = server(Mode::Drop);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(10))
        .unwrap();
    session.push(tone(1_600), secs(10)).unwrap();
    let result = session.wait(secs(10)).expect("the connection dropped");
    let failure = result.unwrap_err();
    assert!(failure.error.retryable(), "{}", failure.error);
}

#[test]
fn server_errors_fail_the_session() {
    let server = server(Mode::Fail);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(10))
        .unwrap();
    let _ = session.push(tone(1_600), secs(10));
    let failure = session.finish(secs(10)).unwrap_err();
    let message = format!("{}", std::error::Error::source(&failure.error).unwrap());
    assert!(message.contains("quota"), "{message}");
    assert!(failure.error.retryable(), "{}", failure.error);
}

#[test]
fn the_slot_is_held_until_the_connection_closes() {
    let server = server(Mode::Normal);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(10))
        .unwrap();
    session.push(tone(1_600), secs(10)).unwrap();
    session.cancel();
    assert!(eventually(Duration::from_secs(5), || engine
        .active_sessions()
        == 0));
    assert!(eventually(Duration::from_secs(5), || server
        .closed
        .load(Ordering::SeqCst)
        == 1));
}

#[test]
fn too_many_hints_fail_start() {
    let server = server(Mode::Normal);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    let hints: Vec<String> = (0..1_001).map(|i| i.to_string()).collect();
    assert!(matches!(
        engine.start(
            speechkit::SampleRate::HZ_16000,
            options().with_hints(hints.iter().map(String::as_str)),
            Duration::from_secs(10)
        ),
        Err(SpeechError::InvalidInput(_))
    ));
}

#[test]
fn unreachable_server_is_retryable() {
    let config = GeminiLiveTranscribeConfig::new("m", Arc::new(Secret::new("k")))
        .with_endpoint("ws://127.0.0.1:1/")
        .with_timeout(Duration::from_secs(2));
    let backend = GeminiLiveTranscribe::new(config, CloudRuntime::owned(1).unwrap()).unwrap();
    let engine = AsrEngine::new(backend);
    let error = engine
        .start(
            speechkit::SampleRate::HZ_16000,
            options(),
            Duration::from_secs(10),
        )
        .unwrap_err();
    assert!(error.retryable(), "{error}");
    let bad =
        GeminiLiveTranscribeConfig::new("m", Arc::new(Secret::new("k"))).with_endpoint("https://x");
    assert!(matches!(
        GeminiLiveTranscribe::new(bad, CloudRuntime::owned(1).unwrap()),
        Err(SpeechError::InvalidInput(_))
    ));
}

#[test]
fn contract_offline() {
    let server = server(Mode::Normal);
    let runtime = CloudRuntime::owned(2).unwrap();
    run_asr_contract(|| engine(&server.url, &runtime));
}

/// Only a real key can answer whether the live service confirms a
/// setup, finalizes on `audioStreamEnd`, and sends interim hypotheses.
#[test]
#[ignore = "needs GEMINI_API_KEY and network"]
fn live_gemini_live_transcribe() {
    let Some(key) = std::env::var("GEMINI_API_KEY")
        .ok()
        .filter(|k| !k.is_empty())
    else {
        return;
    };
    let config =
        GeminiLiveTranscribeConfig::new("gemini-transcribe-live-1", Arc::new(Secret::new(key)));
    let backend = GeminiLiveTranscribe::new(config, CloudRuntime::owned(2).unwrap()).unwrap();
    let engine = AsrEngine::new(backend);
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(30))
        .unwrap();
    session.push(tone(32_000), secs(30)).unwrap();
    let result = session.finish(secs(60));
    assert!(result.is_ok(), "{result:?}");
}
