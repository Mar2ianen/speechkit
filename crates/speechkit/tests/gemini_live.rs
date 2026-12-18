//! Gemini live transcription against a local replay server, plus
//! named ignored tests for questions only a real key can answer.
//!
//! The replay server speaks the format the real service was observed
//! to use: JSON messages in binary WebSocket frames, interim
//! hypotheses per audio chunk, a final transcript with a
//! generation-complete per segment, and `voiceActivity` start and end
//! events with audio offsets.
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
    /// Warns with `goAway` after the first audio message, before any
    /// interim hypothesis.
    GoAwayBeforeInterim,
    /// Warns with `goAway` after an interim hypothesis.
    GoAwayTail,
    /// Sends two finals after the end of the audio.
    TwoFinals,
    /// Never reports speech: the audio is silence.
    NoSpeech,
    /// Delays its final answer to the end of the audio.
    LateFinal,
}

/// Emulates the Live protocol as observed from the real service.
async fn session(
    stream: tokio::net::TcpStream,
    mode: Mode,
    closed: Arc<AtomicUsize>,
    warned: Arc<std::sync::atomic::AtomicBool>,
) {
    serve_session(stream, mode, warned).await;
    closed.fetch_add(1, Ordering::SeqCst);
}

fn activity(kind: &str, offset_secs: f64) -> Value {
    json!({"voiceActivity": {"type": kind, "audioOffset": format!("{offset_secs:.3}s")}})
}

#[expect(
    clippy::result_large_err,
    reason = "tungstenite's handshake callback fixes the error type to an HTTP response"
)]
async fn serve_session(
    stream: tokio::net::TcpStream,
    mode: Mode,
    warned_globally: Arc<std::sync::atomic::AtomicBool>,
) {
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
    let mut started = false;
    let mut warned = false;
    let mut frames = 0_usize;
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
            match mode {
                Mode::Fail => {
                    replies.push(json!({
                        "error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}
                    }));
                    send(&mut ws, replies).await;
                    continue;
                }
                Mode::Drop => return,
                _ => {}
            }
            assert_eq!(audio["mimeType"], "audio/pcm;rate=16000");
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(audio["data"].as_str().unwrap())
                .unwrap();
            assert!(!decoded.is_empty() && decoded.len() % 2 == 0);
            frames += decoded.len() / 2;
            if !started && !matches!(mode, Mode::NoSpeech) {
                started = true;
                replies.push(activity("ACTIVITY_START", 0.0));
            }
            match mode {
                Mode::GoAwayBeforeInterim
                    if !warned && !warned_globally.swap(true, Ordering::SeqCst) =>
                {
                    warned = true;
                    pending = true;
                    replies.push(json!({"goAway": {"timeLeft": "5s"}}));
                }
                Mode::GoAwayTail if !warned && !warned_globally.swap(true, Ordering::SeqCst) => {
                    warned = true;
                    pending = true;
                    replies.push(json!({"goAway": {"timeLeft": "5s"}}));
                    replies.push(json!({
                        "serverContent": {"interimInputTranscription": {"text": "hel"}}
                    }));
                }
                Mode::NoSpeech => {}
                _ => {
                    replies.push(json!({
                        "serverContent": {"interimInputTranscription": {"text": "hello"}}
                    }));
                    pending = true;
                }
            }
        } else if request["realtimeInput"]["audioStreamEnd"].as_bool() == Some(true) {
            if matches!(mode, Mode::LateFinal) {
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
            let secs = frames as f64 / 16_000.0;
            replies.extend(stream_end_replies(mode, pending, started, warned, secs));
            pending = false;
        }
        if !send(&mut ws, replies).await {
            return;
        }
    }
}

fn final_reply(text: &str) -> Value {
    json!({"serverContent": {"inputTranscription": {"text": text}}})
}

/// The replies to the end of the audio: one final and generation-complete
/// per text, then the end of speech. Silence gets no reply at all, as
/// the real service behaves.
fn stream_end_replies(
    mode: Mode,
    pending: bool,
    started: bool,
    warned: bool,
    secs: f64,
) -> Vec<Value> {
    let texts: &[&str] = match mode {
        Mode::TwoFinals => &["one.", "two."],
        Mode::GoAwayTail if warned && pending => &["hello full"],
        Mode::GoAwayBeforeInterim if warned && pending => &["recovered"],
        Mode::NoSpeech => &[],
        _ if pending => &["hello world"],
        _ => &[],
    };
    let mut replies = Vec::new();
    for text in texts {
        replies.push(final_reply(text));
        replies.push(json!({"serverContent": {"generationComplete": true}}));
    }
    if started {
        replies.push(activity("ACTIVITY_END", secs));
    }
    replies
}

/// Sends replies as binary frames, like the real service.
async fn send(
    ws: &mut tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
    replies: Vec<Value>,
) -> bool {
    for reply in replies {
        let bytes = reply.to_string().into_bytes();
        if ws.send(Message::Binary(bytes.into())).await.is_err() {
            return false;
        }
    }
    true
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
        let warned = Arc::new(std::sync::atomic::AtomicBool::new(false));
        async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(session(stream, mode, closed.clone(), warned.clone()));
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
/// as fast as real time, and collects its events. The pause lets the
/// reader task deliver replies (and a `goAway`) before the next chunk.
fn events_of(backend: &dyn AsrBackend, audio: &[f32]) -> Vec<AsrEvent> {
    let sent = Collected::default();
    let mut stream = backend.open(&options(), sent.events()).unwrap();
    for chunk in audio.chunks(1_600) {
        stream.accept(chunk).unwrap();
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
    assert!(
        caps.reports_partials
            && caps.reports_activity
            && caps.accepts_hints
            && caps.accepts_language
    );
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
    // Activity comes from the service with audio offsets.
    let started = events.iter().find_map(|event| match event {
        AsrEvent::SpeechStarted { at } => Some(*at),
        _ => None,
    });
    let ended = events.iter().find_map(|event| match event {
        AsrEvent::SpeechEnded { at, utterance } if utterance.0 == 0 => Some(*at),
        _ => None,
    });
    assert_eq!(started, Some(Duration::ZERO));
    assert_eq!(ended, Some(Duration::from_secs(1)));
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
fn activity_options_are_accepted() {
    let server = server(Mode::Normal);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    for opts in [
        AsrOptions::default().with_turn_end(Duration::from_secs(1)),
        AsrOptions::default().with_end_after_silence(Duration::from_secs(1)),
        AsrOptions::default().with_no_speech_timeout(Duration::from_secs(1)),
    ] {
        let session = engine
            .start(
                speechkit::SampleRate::HZ_16000,
                opts,
                Duration::from_secs(10),
            )
            .unwrap();
        drop(session);
    }
    assert!(eventually(Duration::from_secs(5), || engine
        .active_sessions()
        == 0));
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
fn a_go_away_before_any_interim_finalizes_on_the_old_connection() {
    let server = server(Mode::GoAwayBeforeInterim);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    // The first chunk is answered only with the warning; the
    // reconnect winds the old connection down, the service finalizes
    // its speech there, and the stream goes on.
    let events = events_of(&backend, &tone(3_200));
    check_activity(&events);
    assert_eq!(
        segments(&events),
        [(0, "recovered".to_owned()), (1, "hello world".to_owned())],
        "{events:#?}"
    );
}

#[test]
fn a_go_away_tail_uses_the_final_not_the_interim() {
    let server = server(Mode::GoAwayTail);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    // Interim text the service never finalized must not become a
    // segment: the final the wind-down elicits replaces it whole.
    let events = events_of(&backend, &tone(3_200));
    check_activity(&events);
    assert_eq!(
        segments(&events),
        [(0, "hello full".to_owned()), (1, "hello world".to_owned())],
        "{events:#?}"
    );
}

#[test]
fn two_finals_after_the_end_of_the_audio_both_arrive() {
    let server = server(Mode::TwoFinals);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    let events = events_of(&backend, &tone(1_600));
    check_activity(&events);
    assert_eq!(
        segments(&events),
        [(0, "one.".to_owned()), (1, "two.".to_owned())],
        "{events:#?}"
    );
}

#[test]
fn a_late_final_still_lands_before_the_session_ends() {
    let server = server(Mode::LateFinal);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    let events = events_of(&backend, &tone(1_600));
    assert_eq!(segments(&events), [(0, "hello world".to_owned())]);
}

#[test]
fn a_silence_only_session_finishes_empty() {
    let server = server(Mode::NoSpeech);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(10))
        .unwrap();
    session.push(vec![0.0; 32_000], secs(10)).unwrap();
    // The service answers silence with nothing; finish still ends.
    let transcript = session.finish(secs(15)).unwrap();
    assert!(transcript.segments.is_empty(), "{transcript:?}");
    assert_eq!(transcript.duration, Duration::from_secs(2));
}

#[test]
fn an_empty_session_finishes_at_once() {
    let server = server(Mode::Normal);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(10))
        .unwrap();
    let started = std::time::Instant::now();
    let transcript = session.finish(secs(10)).unwrap();
    assert!(transcript.segments.is_empty());
    assert_eq!(transcript.duration, Duration::ZERO);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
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
/// Observed from the real service: JSON in binary frames, a final and
/// generation-complete per segment, `voiceActivity` with audio
/// offsets, and no answer at all to silence.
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
    // The service paces its processing by arrival, so a real session
    // is fed at realtime pace.
    for chunk in tone(32_000).chunks(1_600) {
        session.push(chunk.to_vec(), secs(30)).unwrap();
        std::thread::sleep(Duration::from_millis(100));
    }
    let result = session.finish(secs(60));
    assert!(result.is_ok(), "{result:?}");
}
