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
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use speechkit::cloud::{CloudRuntime, GeminiLiveTranscribe, GeminiLiveTranscribeConfig};
use speechkit::{
    Secret, SpeechError,
    asr::{AsrBackend, AsrEngine, AsrEvent, AsrOptions, AsrUpdate, AsrUpdates},
};
use speechkit_testkit::{
    asr::Collected,
    contract::asr::{options, run_asr_contract, tone},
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
    DelayedUnannounced,
    SeparatedFinals,
    IdleClose,
    IdleCloseCode(u16),
    IdleDrop,
    OngoingFinals,
    OverlappingSpeech,
    OverlappingSettles,
    WordlessThenSpeech,
    ExplicitEmptyThenSpeech,
    PendingEmptyThenSpeech,
    DelayedFinalWithoutInterim,
    LateInterimAfterEnd,
    TerminalTextShape(TerminalTextShape),
    PriorFinalThenEnd {
        later_final: bool,
    },
    CloseCode(u16),
    /// Record the actual wire bytes across a lifetime rotation. The second
    /// connection either finalizes its own audio or stays completely silent.
    RotationAudio {
        second_final: Option<&'static str>,
        go_away: bool,
        terminal: RotationTerminal,
        second_warning: bool,
    },
}

#[derive(Clone, Copy)]
enum RotationTerminal {
    Quiet,
    Delayed,
    PeerClose(u16),
    IdleClose,
    ServiceError(u16),
}

#[derive(Clone, Copy)]
enum TerminalTextShape {
    Missing,
    Null,
    Number,
    ExplicitEmpty,
}

#[derive(Default)]
struct Observations {
    setups: usize,
    audio: Vec<(Instant, usize)>,
    end: Vec<Instant>,
    rotation_wire: Vec<Vec<WireObservation>>,
}

#[derive(Debug, PartialEq, Eq)]
enum WireObservation {
    Setup(Value),
    Audio(Vec<i16>),
    End,
}

/// Emulates the Live protocol as observed from the real service.
async fn session(
    stream: tokio::net::TcpStream,
    mode: Mode,
    closed: Arc<AtomicUsize>,
    warned: Arc<std::sync::atomic::AtomicBool>,
    observed: Arc<Mutex<Observations>>,
) {
    serve_session(stream, mode, warned, observed).await;
    closed.fetch_add(1, Ordering::SeqCst);
}

fn activity(kind: &str, offset_secs: f64) -> Value {
    json!({"voiceActivity": {"type": kind, "audioOffset": format!("{offset_secs:.3}s")}})
}

#[expect(
    clippy::result_large_err,
    reason = "tungstenite's handshake callback fixes the error type to an HTTP response"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one mock connection keeps the ordered protocol scenario visible"
)]
async fn serve_session(
    stream: tokio::net::TcpStream,
    mode: Mode,
    warned_globally: Arc<std::sync::atomic::AtomicBool>,
    observed: Arc<Mutex<Observations>>,
) {
    let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(
        stream,
        |request: &tokio_tungstenite::tungstenite::handshake::server::Request, response| {
            assert!(
                request
                    .uri()
                    .query()
                    .is_none_or(|query| !query.contains("key="))
            );
            assert_eq!(
                request
                    .headers()
                    .get("x-goog-api-key")
                    .and_then(|v| v.to_str().ok()),
                Some("AIza-test")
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
    let mut finishing = false;
    let mut rotation_connection = None;
    loop {
        let next = if !finishing
            && (matches!(
                mode,
                Mode::IdleClose | Mode::IdleCloseCode(_) | Mode::IdleDrop
            ) || (rotation_connection == Some(1)
                && frames > 0
                && matches!(
                    mode,
                    Mode::RotationAudio {
                        terminal: RotationTerminal::IdleClose,
                        ..
                    }
                ))) {
            if let Ok(next) = tokio::time::timeout(Duration::from_millis(400), ws.next()).await {
                next
            } else {
                if matches!(mode, Mode::IdleDrop) {
                    return;
                }
                let code = match mode {
                    Mode::IdleCloseCode(code) => code,
                    _ => 1008,
                };
                let _ = ws
                    .close(Some(tokio_tungstenite::tungstenite::protocol::CloseFrame {
                        code: code.into(),
                        reason: "idle".into(),
                    }))
                    .await;
                return;
            }
        } else {
            ws.next().await
        };
        let Some(Ok(message)) = next else {
            return;
        };
        if matches!(message, Message::Close(_)) {
            // Flush the peer's close response before leaving the connection.
            let _ = ws.flush().await;
            return;
        }
        let Message::Text(text) = message else {
            continue;
        };
        let request: Value = serde_json::from_str(&text).unwrap();
        let mut replies = Vec::new();
        if request.get("setup").is_some() {
            {
                let mut observations = observed.lock().unwrap();
                observations.setups += 1;
                if matches!(mode, Mode::RotationAudio { .. }) {
                    assert!(rotation_connection.is_none());
                    rotation_connection = Some(observations.rotation_wire.len());
                    observations
                        .rotation_wire
                        .push(vec![WireObservation::Setup(request["setup"].clone())]);
                }
            }
            assert_eq!(request["setup"]["model"], "models/gemini-transcribe-live-1");
            assert_eq!(
                request["setup"]["generationConfig"]["responseModalities"],
                json!(["TEXT"])
            );
            if let Mode::CloseCode(code) = mode {
                let _ = ws
                    .close(Some(tokio_tungstenite::tungstenite::protocol::CloseFrame {
                        code: code.into(),
                        reason: "AIza-test rejected".into(),
                    }))
                    .await;
                return;
            }
            let mut setup_reply = json!({"setupComplete": {}});
            if matches!(
                mode,
                Mode::RotationAudio {
                    second_warning: true,
                    ..
                }
            ) && rotation_connection == Some(1)
            {
                setup_reply["goAway"] = json!({"timeLeft":"5s"});
            }
            replies.push(setup_reply);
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
            observed
                .lock()
                .unwrap()
                .audio
                .push((Instant::now(), decoded.len() / 2));
            if matches!(mode, Mode::RotationAudio { .. }) {
                let connection = rotation_connection.unwrap();
                let pcm: Vec<_> = decoded
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| i16::from_le_bytes(*pair))
                    .collect();
                observed.lock().unwrap().rotation_wire[connection]
                    .push(WireObservation::Audio(pcm));
                if connection == 0 && frames == 1_600 {
                    let mut first = final_reply("First marker.");
                    if matches!(mode, Mode::RotationAudio { go_away: true, .. }) {
                        first["goAway"] = json!({"timeLeft":"5s"});
                    }
                    replies.push(first);
                }
                if !send(&mut ws, replies).await {
                    return;
                }
                continue;
            }
            if matches!(
                mode,
                Mode::OverlappingSettles
                    | Mode::WordlessThenSpeech
                    | Mode::ExplicitEmptyThenSpeech
                    | Mode::PendingEmptyThenSpeech
                    | Mode::DelayedFinalWithoutInterim
            ) {
                let mut events = vec![activity("ACTIVITY_START", 0.0)];
                if matches!(
                    mode,
                    Mode::OverlappingSettles | Mode::PendingEmptyThenSpeech
                ) {
                    events.push(
                        json!({"serverContent":{"interimInputTranscription":{"text":"first"}}}),
                    );
                }
                events.push(activity("ACTIVITY_END", 0.02));
                if matches!(
                    mode,
                    Mode::ExplicitEmptyThenSpeech | Mode::PendingEmptyThenSpeech
                ) {
                    events.push(final_reply(""));
                    events.push(json!({"serverContent":{"generationComplete":true}}));
                }
                events.push(activity("ACTIVITY_START", 0.03));
                events
                    .push(json!({"serverContent":{"interimInputTranscription":{"text":"second"}}}));
                events.push(activity("ACTIVITY_END", 0.08));
                if matches!(
                    mode,
                    Mode::OverlappingSettles | Mode::DelayedFinalWithoutInterim
                ) {
                    events.push(final_reply("First."));
                    events.push(json!({"serverContent":{"generationComplete":true}}));
                }
                events.push(final_reply("Second."));
                events.push(json!({"serverContent":{"generationComplete":true}}));
                if !send(&mut ws, events).await {
                    return;
                }
                continue;
            }
            if let Mode::TerminalTextShape(shape) = mode {
                let finalized = match shape {
                    TerminalTextShape::Missing => json!({}),
                    TerminalTextShape::Null => json!({"text": null}),
                    TerminalTextShape::Number => json!({"text": 7}),
                    TerminalTextShape::ExplicitEmpty => json!({"text": ""}),
                };
                if !send(
                    &mut ws,
                    vec![
                        final_reply("Confirmed."),
                        json!({"serverContent":{"interimInputTranscription":{"text":"pending"}}}),
                        json!({"serverContent":{"inputTranscription":finalized,"generationComplete":true}}),
                    ],
                ).await {
                    return;
                }
                continue;
            }
            if matches!(mode, Mode::OverlappingSpeech | Mode::LateInterimAfterEnd) {
                let mut events = vec![activity("ACTIVITY_START", 0.0)];
                if matches!(mode, Mode::OverlappingSpeech) {
                    events.push(
                        json!({"serverContent":{"interimInputTranscription":{"text":"first"}}}),
                    );
                }
                events.push(activity("ACTIVITY_END", 0.05));
                if matches!(mode, Mode::OverlappingSpeech) {
                    events.push(activity("ACTIVITY_START", 0.06));
                } else {
                    events.push(
                        json!({"serverContent":{"interimInputTranscription":{"text":"late"}}}),
                    );
                }
                if !send(&mut ws, events).await {
                    return;
                }
                continue;
            }
            if let Mode::PriorFinalThenEnd { later_final } = mode {
                let events = if frames == 1_600 {
                    vec![
                        activity("ACTIVITY_START", 0.0),
                        final_reply("Confirmed."),
                        activity("ACTIVITY_END", 0.02),
                        json!({"serverContent":{"generationComplete":true}}),
                    ]
                } else if frames == 3_200 {
                    vec![
                        activity("ACTIVITY_START", 0.15),
                        json!({"serverContent":{"interimInputTranscription":{"text":"unconfirmed"}}}),
                        activity("ACTIVITY_END", 0.18),
                        json!({"serverContent":{"generationComplete":true,"turnComplete":true}}),
                    ]
                } else if frames == 4_800 && later_final {
                    vec![
                        activity("ACTIVITY_START", 0.25),
                        json!({"serverContent":{"interimInputTranscription":{"text":"competing"}}}),
                        activity("ACTIVITY_END", 0.28),
                        final_reply("Later receipt."),
                    ]
                } else {
                    Vec::new()
                };
                if !send(&mut ws, events).await {
                    return;
                }
                continue;
            }
            if matches!(mode, Mode::OngoingFinals) {
                let begin = (frames - decoded.len() / 2) as f64 / 16_000.0;
                let end = frames as f64 / 16_000.0;
                if !send(
                    &mut ws,
                    vec![
                        activity("ACTIVITY_START", begin),
                        json!({"serverContent":{"interimInputTranscription":{"text":"now"}}}),
                        final_reply("Now."),
                        activity("ACTIVITY_END", end),
                        json!({"serverContent":{"generationComplete":true}}),
                    ],
                )
                .await
                {
                    return;
                }
                continue;
            }
            if !started
                && !matches!(
                    mode,
                    Mode::NoSpeech
                        | Mode::DelayedUnannounced
                        | Mode::SeparatedFinals
                        | Mode::IdleClose
                )
            {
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
                Mode::NoSpeech
                | Mode::IdleClose
                | Mode::DelayedUnannounced
                | Mode::SeparatedFinals
                | Mode::RotationAudio { .. } => {}
                _ => {
                    replies.push(json!({
                        "serverContent": {"interimInputTranscription": {"text": "hello"}}
                    }));
                    pending = true;
                }
            }
        } else if request["realtimeInput"]["audioStreamEnd"].as_bool() == Some(true) {
            finishing = true;
            observed.lock().unwrap().end.push(Instant::now());
            if let Mode::RotationAudio {
                second_final,
                terminal,
                ..
            } = mode
            {
                let connection = rotation_connection.unwrap();
                observed.lock().unwrap().rotation_wire[connection].push(WireObservation::End);
                if connection == 1 {
                    match terminal {
                        RotationTerminal::Quiet | RotationTerminal::IdleClose => {}
                        RotationTerminal::Delayed => {
                            tokio::time::sleep(Duration::from_millis(150)).await;
                        }
                        RotationTerminal::PeerClose(code) => {
                            let _ = ws
                                .close(Some(tokio_tungstenite::tungstenite::protocol::CloseFrame {
                                    code: code.into(),
                                    reason: "fixture".into(),
                                }))
                                .await;
                            return;
                        }
                        RotationTerminal::ServiceError(code) => {
                            replies.push(json!({"error":{"code":code,"status":if code==429{"RESOURCE_EXHAUSTED"}else{"INVALID_ARGUMENT"}}}));
                            if !send(&mut ws, replies).await {
                                return;
                            }
                            continue;
                        }
                    }
                    if let Some(text) = second_final {
                        replies.push(final_reply(text));
                    }
                }
                if !send(&mut ws, replies).await {
                    return;
                }
                continue;
            }
            if matches!(mode, Mode::LateFinal) {
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
            if matches!(mode, Mode::DelayedUnannounced | Mode::SeparatedFinals) {
                if matches!(mode, Mode::SeparatedFinals)
                    && !send(
                        &mut ws,
                        vec![
                            final_reply("one."),
                            json!({"serverContent": {"generationComplete": true}}),
                        ],
                    )
                    .await
                {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(1300)).await;
                if !send(
                    &mut ws,
                    vec![
                        final_reply("two."),
                        json!({"serverContent": {"generationComplete": true}}),
                    ],
                )
                .await
                {
                    return;
                }
                continue;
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
    observed: Arc<Mutex<Observations>>,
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
    let observed = Arc::new(Mutex::new(Observations::default()));
    runtime.spawn({
        let closed = closed.clone();
        let observed = observed.clone();
        let warned = Arc::new(std::sync::atomic::AtomicBool::new(false));
        async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(session(
                    stream,
                    mode,
                    closed.clone(),
                    warned.clone(),
                    observed.clone(),
                ));
            }
        }
    });
    Server {
        _runtime: runtime,
        url,
        closed,
        observed,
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

/// Streams `audio` through a session in 100 ms blocks and collects events;
/// the backend enforces realtime pacing.
fn events_of(backend: &dyn AsrBackend, audio: &[f32]) -> Vec<AsrEvent> {
    let sent = Collected::default();
    let mut stream = backend.open(&options(), sent.events()).unwrap();
    for chunk in audio.chunks(1_600) {
        stream.accept(chunk).unwrap();
        std::thread::sleep(Duration::from_millis(50));
    }
    stream.finish().unwrap();
    drop(stream);
    assert!(
        sent.failure().is_none(),
        "unexpected asynchronous session failure: {:?}",
        sent.failure()
    );
    let events = sent.take();
    check_continuous_events(&events);
    events
}

fn check_continuous_events(events: &[AsrEvent]) {
    assert!(
        events
            .iter()
            .all(|e| matches!(e, AsrEvent::Partial(_) | AsrEvent::Segment(_)))
    );
    let mut end = Duration::ZERO;
    let mut last_id = None;
    for event in events {
        if let AsrEvent::Segment(segment) = event {
            assert_eq!(segment.start, end);
            assert!(segment.end >= segment.start);
            assert!(last_id.is_none_or(|id| segment.utterance > id));
            end = segment.end;
            last_id = Some(segment.utterance);
        }
    }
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
            && !caps.reports_activity
            && caps.accepts_hints
            && caps.accepts_language
    );
    let events = events_of(&backend, &tone(16_000));
    check_continuous_events(&events);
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
fn activity_options_are_rejected_before_backend_open() {
    // The local peer records setups; capability rejection must not open it.
    let server = server(Mode::Normal);
    let engine = engine(&server.url, &CloudRuntime::owned(1).unwrap());
    for opts in [
        AsrOptions::default().with_turn_end(Duration::from_secs(1)),
        AsrOptions::default().with_end_after_silence(Duration::from_secs(1)),
        AsrOptions::default().with_no_speech_timeout(Duration::from_secs(1)),
    ] {
        let failure = engine
            .start(speechkit::SampleRate::HZ_16000, opts, secs(10))
            .err()
            .unwrap();
        assert!(matches!(failure, SpeechError::Unsupported(_)));
    }
    assert_eq!(engine.active_sessions(), 0);
    assert_eq!(server.closed.load(Ordering::SeqCst), 0);
    let observed = server.observed.lock().unwrap();
    assert_eq!(observed.setups, 0);
    assert!(observed.audio.is_empty());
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
    check_continuous_events(&events);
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
    check_continuous_events(&events);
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
    check_continuous_events(&events);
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
fn unannounced_late_and_separated_finals_are_not_lost() {
    for (mode, expected) in [
        (Mode::DelayedUnannounced, vec![(0, "two.".to_owned())]),
        (
            Mode::SeparatedFinals,
            vec![(0, "one.".to_owned()), (1, "two.".to_owned())],
        ),
    ] {
        let server = server(mode);
        let backend =
            GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap())
                .unwrap();
        assert_eq!(segments(&events_of(&backend, &tone(1_600))), expected);
    }
}

#[test]
fn bulk_input_is_paced_by_the_backend() {
    let server = server(Mode::Normal);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    let col = Collected::default();
    let mut stream = backend.open(&options(), col.events()).unwrap();
    let start = std::time::Instant::now();
    stream.accept(&tone(4_800)).unwrap();
    assert!(start.elapsed() >= Duration::from_millis(190));
    stream.finish().unwrap();
    drop(stream);
    assert!(col.failure().is_none());
    assert_eq!(segments(&col.take()), [(0, "hello world".to_owned())]);
    let observed = server.observed.lock().unwrap();
    assert_eq!(
        observed
            .audio
            .iter()
            .map(|(_, frames)| *frames)
            .collect::<Vec<_>>(),
        [1600; 3]
    );
    for pair in observed.audio.windows(2) {
        assert!(pair[1].0.duration_since(pair[0].0) >= Duration::from_millis(70));
    }
    assert_eq!(observed.end.len(), 1);
    assert!(observed.end[0].duration_since(observed.audio[2].0) >= Duration::from_millis(70));
}

#[test]
fn invalid_setup_close_codes_are_not_retryable_and_reasons_are_private() {
    for code in [1007, 1008, 1011] {
        let server = server(Mode::CloseCode(code));
        let backend =
            GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap())
                .unwrap();
        let col = Collected::default();
        let error = backend
            .open(&options(), col.events())
            .err()
            .expect("setup rejected");
        assert_eq!(error.retryable(), code == 1011);
        let text = format!("{error:?} {error} {:?}", std::error::Error::source(&error));
        assert!(!text.contains("AIza-test"));
        assert!(text.contains(&code.to_string()));
    }
}

#[test]
fn idle_close_without_pending_speech_can_resume() {
    let server = server(Mode::IdleClose);
    let backend = GeminiLiveTranscribe::new(
        config(&server.url).with_idle_limit(Duration::from_millis(100)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let col = Collected::default();
    let mut stream = backend.open(&options(), col.events()).unwrap();
    assert!(eventually(Duration::from_secs(2), || server
        .closed
        .load(Ordering::SeqCst)
        == 1));
    assert!(col.failure().is_none());
    stream.accept(&tone(1_600)).unwrap();
    stream.finish().unwrap();
    drop(stream);
    assert!(col.failure().is_none());
}

#[test]
fn idle_does_not_hide_unexpected_peer_failures() {
    for (mode, retryable) in [
        (Mode::IdleCloseCode(1007), false),
        (Mode::IdleCloseCode(1011), true),
        (Mode::IdleDrop, true),
    ] {
        let server = server(mode);
        let backend = GeminiLiveTranscribe::new(
            config(&server.url).with_idle_limit(Duration::from_millis(100)),
            CloudRuntime::owned(1).unwrap(),
        )
        .unwrap();
        let col = Collected::default();
        let mut stream = backend.open(&options(), col.events()).unwrap();
        assert!(eventually(Duration::from_secs(2), || col
            .failure()
            .is_some()));
        assert_eq!(
            stream.accept(&tone(1_600)).unwrap_err().retryable(),
            retryable
        );
        assert_eq!(server.closed.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn repeated_lifetime_rotations_preserve_distinct_utterances() {
    let server = server(Mode::Normal);
    let backend = GeminiLiveTranscribe::new(
        config(&server.url)
            .with_connection_limit(Duration::from_millis(220))
            .with_finish_quiet(Duration::from_millis(50)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let events = events_of(&backend, &tone(12_800));
    check_continuous_events(&events);
    let segments = segments(&events);
    assert!(segments.len() >= 3, "{segments:?}");
    assert!(
        segments
            .iter()
            .enumerate()
            .all(|(i, (id, text))| *id == i as u64 && text == "hello world")
    );
}

#[test]
fn ongoing_finals_account_for_all_submitted_frames() {
    let server = server(Mode::OngoingFinals);
    let backend =
        GeminiLiveTranscribe::new(config(&server.url), CloudRuntime::owned(1).unwrap()).unwrap();
    let events = events_of(&backend, &tone(4_800));
    check_continuous_events(&events);
    let ends: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let AsrEvent::Segment(s) = e {
                Some((s.utterance.0, s.start, s.end))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        ends,
        (0..3)
            .map(|id| (
                id,
                Duration::from_millis(id * 100),
                Duration::from_millis((id + 1) * 100)
            ))
            .collect::<Vec<_>>()
    );
}

#[test]
fn idle_close_with_pending_speech_is_a_failure() {
    let server = server(Mode::IdleCloseCode(1008));
    let backend = GeminiLiveTranscribe::new(
        config(&server.url).with_idle_limit(Duration::from_millis(100)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let col = Collected::default();
    let mut stream = backend.open(&options(), col.events()).unwrap();
    stream.accept(&tone(1_600)).unwrap();
    assert!(eventually(Duration::from_secs(2), || col
        .failure()
        .is_some()));
    assert!(stream.finish().is_err());
}

#[test]
fn unlabelled_finals_are_committed_in_arrival_order_without_vad_ids() {
    for (mode, expected) in [
        (
            Mode::ExplicitEmptyThenSpeech,
            vec![(0, "Second.".to_owned())],
        ),
        (Mode::WordlessThenSpeech, vec![(0, "Second.".to_owned())]),
        (
            Mode::PendingEmptyThenSpeech,
            vec![(0, String::new()), (1, "Second.".to_owned())],
        ),
        (
            Mode::DelayedFinalWithoutInterim,
            vec![(0, "First.".to_owned()), (1, "Second.".to_owned())],
        ),
        (
            Mode::OverlappingSettles,
            vec![(0, "First.".to_owned()), (1, "Second.".to_owned())],
        ),
    ] {
        let server = server(mode);
        let backend = GeminiLiveTranscribe::new(
            config(&server.url).with_finish_quiet(Duration::from_millis(100)),
            CloudRuntime::owned(1).unwrap(),
        )
        .unwrap();
        let events = events_of(&backend, &tone(1_600));
        assert_eq!(segments(&events), expected);
        // Arrival order is independent of the mock's VAD offsets.
        for event in events {
            if let AsrEvent::Segment(segment) = event {
                assert_eq!(segment.end, Duration::from_millis(100));
            }
        }
    }
}

#[test]
fn malformed_final_after_interim_fails_without_retiring_it_as_empty() {
    for shape in [
        TerminalTextShape::Missing,
        TerminalTextShape::Null,
        TerminalTextShape::Number,
        TerminalTextShape::ExplicitEmpty,
    ] {
        let server = server(Mode::TerminalTextShape(shape));
        let backend = GeminiLiveTranscribe::new(
            config(&server.url)
                .with_timeout(Duration::from_secs(1))
                .with_finish_quiet(Duration::from_millis(100)),
            CloudRuntime::owned(1).unwrap(),
        )
        .unwrap();
        let col = Collected::default();
        let mut stream = backend.open(&options(), col.events()).unwrap();
        let result = stream.accept(&tone(1_600)).and_then(|()| stream.finish());
        let explicit = matches!(shape, TerminalTextShape::ExplicitEmpty);
        if explicit {
            assert!(result.is_ok());
        } else {
            let error = result.unwrap_err();
            assert!(matches!(&error, SpeechError::Backend { .. }));
            assert!(!error.retryable());
            assert_eq!(
                std::error::Error::source(&error).unwrap().to_string(),
                "the server sent an input transcription without string text"
            );
        }
        drop(stream);
        let events = col.take();
        check_continuous_events(&events);
        assert!(events.iter().any(|e| matches!(e, AsrEvent::Partial(p)
            if p.utterance.0 == 1 && p.text == "pending")));
        let mut expected = vec![(0, "Confirmed.".to_owned())];
        if explicit {
            expected.push((1, String::new()));
        }
        assert_eq!(segments(&events), expected);
    }
}

#[test]
fn unconfirmed_interim_fails_without_inventing_segments() {
    for mode in [Mode::OverlappingSpeech, Mode::LateInterimAfterEnd] {
        let server = server(mode);
        let backend = GeminiLiveTranscribe::new(
            config(&server.url)
                .with_timeout(Duration::from_secs(1))
                .with_finish_quiet(Duration::from_millis(100)),
            CloudRuntime::owned(1).unwrap(),
        )
        .unwrap();
        let col = Collected::default();
        let mut stream = backend.open(&options(), col.events()).unwrap();
        stream.accept(&tone(1_600)).unwrap();
        assert!(stream.finish().unwrap_err().retryable());
        drop(stream);
        let events = col.take();
        check_continuous_events(&events);
        assert!(segments(&events).is_empty());
    }
}

fn wait_for_transcript_update(
    updates: &mut AsrUpdates,
    observed: &mut Vec<AsrUpdate>,
    final_id: bool,
) {
    loop {
        let event = updates.recv(secs(10)).unwrap();
        assert!(
            !matches!(&event, AsrUpdate::Closed(_)),
            "closed before expected transcript update"
        );
        let done = if final_id {
            matches!(&event, AsrUpdate::Segment(s) if s.utterance.0 == 0)
        } else {
            matches!(&event, AsrUpdate::Partial(p) if p.utterance.0 == 1)
        };
        observed.push(event);
        if done {
            return;
        }
    }
}

#[test]
fn incomplete_continuous_history_retains_prior_final_without_fake_activity() {
    check_continuous_history(false);
}

#[test]
fn later_final_after_overlapping_vad_preserves_continuous_history() {
    check_continuous_history(true);
}

fn check_continuous_history(later_final: bool) {
    let server = server(Mode::PriorFinalThenEnd { later_final });
    let backend = GeminiLiveTranscribe::new(
        config(&server.url)
            .with_timeout(Duration::from_secs(1))
            .with_finish_quiet(Duration::from_millis(100)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let engine = AsrEngine::new(backend);
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(10))
        .unwrap();
    let mut updates = session.updates();
    let mut observed = Vec::new();
    session.push(tone(1_600), secs(10)).unwrap();
    wait_for_transcript_update(&mut updates, &mut observed, true);
    session.push(tone(1_600), secs(10)).unwrap();
    wait_for_transcript_update(&mut updates, &mut observed, false);
    session.push(tone(1_600), secs(10)).unwrap();
    let result = session.finish(secs(10));
    let expected = if later_final {
        result.unwrap()
    } else {
        let failure = result.unwrap_err();
        assert!(failure.error.retryable());
        failure.confirmed
    };
    assert_eq!(expected.segments.len(), if later_final { 2 } else { 1 });
    assert_eq!(expected.segments[0].utterance.0, 0);
    assert_eq!(expected.segments[0].text, "Confirmed.");
    assert_eq!(expected.segments[0].start, Duration::ZERO);
    assert_eq!(expected.segments[0].end, Duration::from_millis(100));
    if later_final {
        assert_eq!(expected.duration, Duration::from_millis(300));
        assert_eq!(expected.segments[1].utterance.0, 1);
        assert_eq!(expected.segments[1].text, "Later receipt.");
        assert_eq!(expected.segments[1].start, Duration::from_millis(100));
        assert_eq!(expected.segments[1].end, Duration::from_millis(300));
    }
    loop {
        let event = updates.recv(secs(10)).unwrap();
        if let AsrUpdate::Closed(result) = event {
            let closed = if later_final {
                result.unwrap()
            } else {
                result.unwrap_err().confirmed
            };
            assert_eq!(closed, expected);
            break;
        }
        observed.push(event);
    }
    assert!(
        observed
            .iter()
            .all(|e| matches!(e, AsrUpdate::Partial(_) | AsrUpdate::Segment(_)))
    );
    let segments: Vec<_> = observed
        .into_iter()
        .filter_map(|e| match e {
            AsrUpdate::Segment(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(segments, expected.segments);
}

// Use exactly representable PCM samples. Adjacent blocks differ in sign and
// magnitude, so count-only or zero-only substitution cannot pass this witness.
fn rotation_marker(positive: bool) -> Vec<i16> {
    (0..1_600)
        .map(|i| {
            let value = i16::try_from(i + 1).unwrap();
            if positive { value } else { -value * 2 }
        })
        .collect()
}

fn rotation_samples(pcm: &[i16]) -> Vec<f32> {
    pcm.iter()
        .map(|&sample| f32::from(sample) / 32_768.0)
        .collect()
}

fn assert_rotation_wire(observed: &Observations, first: &[i16], second: &[i16], go_away: bool) {
    assert_eq!(observed.setups, 2);
    assert_eq!(observed.end.len(), 2);
    assert_eq!(observed.rotation_wire.len(), 2);
    let first_wire = &observed.rotation_wire[0];
    let second_wire = &observed.rotation_wire[1];
    let setup = first_wire
        .first()
        .and_then(|event| match event {
            WireObservation::Setup(setup) => Some(setup),
            _ => None,
        })
        .unwrap();
    let mut expected_first = vec![
        WireObservation::Setup(setup.clone()),
        WireObservation::Audio(first.to_vec()),
    ];
    if !go_away {
        expected_first.push(WireObservation::Audio(vec![0; 1600]));
    }
    expected_first.push(WireObservation::End);
    assert_eq!(first_wire, &expected_first);
    assert_eq!(
        second_wire.as_slice(),
        [
            WireObservation::Setup(setup.clone()),
            WireObservation::Audio(second.to_vec()),
            WireObservation::End,
        ]
    );
}

fn assert_rotation_failure(f: &speechkit::asr::AsrFailure, terminal: RotationTerminal) {
    let expected_retryable = !matches!(terminal, RotationTerminal::ServiceError(400));
    assert!(
        matches!(&f.error,SpeechError::Backend{backend,retryable,..} if backend=="gemini-live"&&*retryable==expected_retryable)
    );
    let detail = std::error::Error::source(&f.error).unwrap().to_string();
    let expected = match terminal {
        RotationTerminal::PeerClose(code) | RotationTerminal::ServiceError(code) => {
            format!("code {code}")
        }
        _ => "transcription continuity is unconfirmed".into(),
    };
    assert!(
        detail.contains(&expected),
        "unexpected terminal error: {detail}"
    );
}

fn check_rotation_terminal(
    result: speechkit::asr::AsrResult,
    updates: &mut AsrUpdates,
    observed: &mut Vec<AsrUpdate>,
    expect_success: bool,
    terminal: RotationTerminal,
) -> speechkit::asr::Transcript {
    assert_eq!(
        result.is_ok(),
        expect_success,
        "unexpected finish classification"
    );
    let transcript = match result {
        Ok(t) => t,
        Err(f) => {
            assert_rotation_failure(&f, terminal);
            f.confirmed
        }
    };
    loop {
        let event = updates.recv(secs(3)).unwrap();
        if let AsrUpdate::Closed(result) = event {
            match result {
                Ok(t) => {
                    assert!(expect_success);
                    assert_eq!(t, transcript);
                }
                Err(f) => {
                    assert!(!expect_success);
                    assert_rotation_failure(&f, terminal);
                    assert_eq!(f.confirmed, transcript);
                }
            }
            break;
        }
        observed.push(event);
    }
    transcript
}

fn check_rotation_wire(
    second_final: Option<&'static str>,
    go_away: bool,
    nonzero: bool,
    expect_success: bool,
    terminal: RotationTerminal,
) {
    let server = server(Mode::RotationAudio {
        second_final,
        go_away,
        terminal,
        second_warning: false,
    });
    // Leave scheduling headroom before the first wire barrier on loaded CI.
    let lifetime = Duration::from_secs(2);
    let backend = GeminiLiveTranscribe::new(
        config(&server.url)
            .with_connection_limit(lifetime)
            .with_timeout(Duration::from_secs(1))
            .with_finish_quiet(Duration::from_millis(50)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let engine = AsrEngine::new(backend);
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(3))
        .unwrap();
    let mut updates = session.updates();
    let mut observed = Vec::new();
    let first = rotation_marker(true);
    let second = if nonzero {
        rotation_marker(false)
    } else {
        vec![0; 1600]
    };
    session.push(rotation_samples(&first), secs(3)).unwrap();
    wait_for_transcript_update(&mut updates, &mut observed, true);
    if !go_away {
        session.push(vec![0.0; 1_600], secs(3)).unwrap();
        assert!(eventually(Duration::from_secs(1), || {
            server
                .observed
                .lock()
                .unwrap()
                .rotation_wire
                .first()
                .is_some_and(|wire| wire.len() == 3)
        }));
        // The wire barrier proves the first marker AND the following silence
        // arrived before the wait. Waiting one entire configured lifetime from
        // that barrier guarantees a due rotation before the next audio block.
        // No application event, goAway, or artificial VAD triggers this rotation.
        std::thread::sleep(lifetime);
    }
    session.push(rotation_samples(&second), secs(3)).unwrap();
    let transcript = check_rotation_terminal(
        session.finish(secs(3)),
        &mut updates,
        &mut observed,
        expect_success,
        terminal,
    );
    assert!(observed.iter().all(|e| matches!(e, AsrUpdate::Segment(_))));
    let committed: Vec<_> = observed
        .into_iter()
        .filter_map(|e| match e {
            AsrUpdate::Segment(segment) => Some(segment),
            _ => None,
        })
        .collect();
    assert_eq!(committed, transcript.segments);
    if expect_success {
        assert_eq!(
            transcript.duration,
            Duration::from_millis(if go_away { 200 } else { 300 })
        );
    }
    let marker_expected = second_final.is_some_and(|x| !x.is_empty());
    assert_eq!(committed.len(), if marker_expected { 2 } else { 1 });
    assert_eq!(committed[0].utterance.0, 0);
    assert_eq!(committed[0].text, "First marker.");
    assert_eq!(committed[0].start, Duration::ZERO);
    assert_eq!(committed[0].end, Duration::from_millis(100));
    if marker_expected {
        assert_eq!(committed[1].utterance.0, 1);
        assert_eq!(committed[1].text, "Second marker.");
        assert_eq!(committed[1].start, Duration::from_millis(100));
        assert_eq!(
            committed[1].end,
            Duration::from_millis(if go_away { 200 } else { 300 })
        );
    }
    assert!(eventually(Duration::from_secs(1), || server
        .closed
        .load(Ordering::SeqCst)
        == 2));
    assert_rotation_wire(&server.observed.lock().unwrap(), &first, &second, go_away);
}

#[test]
fn lifetime_rotation_preserves_exact_pcm_and_final_history() {
    check_rotation_wire(
        Some("Second marker."),
        false,
        true,
        true,
        RotationTerminal::Quiet,
    );
}

#[test]
fn lifetime_rotation_with_no_provider_reply_preserves_only_confirmed_history() {
    check_rotation_wire(None, false, true, false, RotationTerminal::Quiet);
}

#[test]
fn goaway_rotation_without_final_is_retryable_and_keeps_history() {
    check_rotation_wire(None, true, true, false, RotationTerminal::Quiet);
}
#[test]
fn goaway_rotation_with_final_is_successful() {
    check_rotation_wire(
        Some("Second marker."),
        true,
        true,
        true,
        RotationTerminal::Quiet,
    );
}
#[test]
fn resumed_pcm_silence_without_final_is_successful() {
    check_rotation_wire(None, true, false, true, RotationTerminal::Quiet);
}
#[test]
fn explicit_empty_final_is_a_receipt_even_on_resumed_nonzero_pcm() {
    check_rotation_wire(Some(""), true, true, true, RotationTerminal::Quiet);
}

#[test]
fn resumed_terminal_close_and_service_error_precedence() {
    for terminal in [
        RotationTerminal::PeerClose(1000),
        RotationTerminal::PeerClose(1011),
        RotationTerminal::ServiceError(429),
        RotationTerminal::ServiceError(400),
    ] {
        check_rotation_wire(None, true, true, false, terminal);
    }
}
#[test]
fn replacement_late_final_after_quiet_before_deadline_is_retained() {
    check_rotation_wire(
        Some("Second marker."),
        true,
        true,
        true,
        RotationTerminal::Delayed,
    );
}
#[test]
fn replacement_with_no_final_fails_before_another_connection_and_retains_history() {
    let server = server(Mode::RotationAudio {
        second_final: None,
        go_away: true,
        terminal: RotationTerminal::Quiet,
        second_warning: true,
    });
    let backend = GeminiLiveTranscribe::new(
        config(&server.url)
            .with_timeout(Duration::from_millis(400))
            .with_finish_quiet(Duration::from_millis(30)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let engine = AsrEngine::new(backend);
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(3))
        .unwrap();
    let mut updates = session.updates();
    let mut observed = Vec::new();
    session
        .push(rotation_samples(&rotation_marker(true)), secs(3))
        .unwrap();
    wait_for_transcript_update(&mut updates, &mut observed, true);
    session
        .push(rotation_samples(&rotation_marker(false)), secs(3))
        .unwrap();
    assert!(eventually(Duration::from_secs(2), || server
        .observed
        .lock()
        .unwrap()
        .rotation_wire
        .get(1)
        .is_some_and(|x| x.len() == 2)));
    let _ = session.push(tone(1600), secs(3));
    let result = session.finish(secs(3)).unwrap_err();
    assert!(result.error.retryable());
    assert!(
        std::error::Error::source(&result.error)
            .unwrap()
            .to_string()
            .contains("transcription continuity is unconfirmed")
    );
    assert_eq!(result.confirmed.segments.len(), 1);
    assert_eq!(result.confirmed.segments[0].text, "First marker.");
    assert_eq!(server.observed.lock().unwrap().setups, 2);
    assert!(eventually(Duration::from_secs(2), || server
        .closed
        .load(Ordering::SeqCst)
        == 2));
}
#[test]
fn accepted_idle_close_does_not_hide_unconfirmed_replacement() {
    let server = server(Mode::RotationAudio {
        second_final: None,
        go_away: true,
        terminal: RotationTerminal::IdleClose,
        second_warning: false,
    });
    let backend = GeminiLiveTranscribe::new(
        config(&server.url)
            .with_idle_limit(Duration::from_millis(100))
            .with_timeout(Duration::from_secs(1))
            .with_finish_quiet(Duration::from_millis(30)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let engine = AsrEngine::new(backend);
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(3))
        .unwrap();
    let mut updates = session.updates();
    let mut seen = Vec::new();
    session
        .push(rotation_samples(&rotation_marker(true)), secs(3))
        .unwrap();
    wait_for_transcript_update(&mut updates, &mut seen, true);
    session
        .push(rotation_samples(&rotation_marker(false)), secs(3))
        .unwrap();
    assert!(eventually(Duration::from_secs(2), || server
        .closed
        .load(Ordering::SeqCst)
        == 2));
    let result = session.finish(secs(3)).unwrap_err();
    assert!(result.error.retryable());
    assert!(
        std::error::Error::source(&result.error)
            .unwrap()
            .to_string()
            .contains("transcription continuity is unconfirmed")
    );
    assert_eq!(result.confirmed.segments.len(), 1);
    assert_eq!(server.observed.lock().unwrap().setups, 2);
}
#[test]
fn multiple_successful_connections_before_missing_final_keep_both_segments() {
    let server = server(Mode::RotationAudio {
        second_final: Some("Second marker."),
        go_away: true,
        terminal: RotationTerminal::Quiet,
        second_warning: true,
    });
    let backend = GeminiLiveTranscribe::new(
        config(&server.url)
            .with_timeout(Duration::from_millis(500))
            .with_finish_quiet(Duration::from_millis(30)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let engine = AsrEngine::new(backend);
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(3))
        .unwrap();
    let mut updates = session.updates();
    let mut seen = Vec::new();
    session
        .push(rotation_samples(&rotation_marker(true)), secs(3))
        .unwrap();
    wait_for_transcript_update(&mut updates, &mut seen, true);
    session
        .push(rotation_samples(&rotation_marker(false)), secs(3))
        .unwrap();
    assert!(eventually(Duration::from_secs(2), || server
        .observed
        .lock()
        .unwrap()
        .rotation_wire
        .get(1)
        .is_some_and(|x| x.len() == 2)));
    session.push(tone(1600), secs(3)).unwrap();
    let result = session.finish(secs(3)).unwrap_err();
    assert!(result.error.retryable());
    assert!(
        std::error::Error::source(&result.error)
            .unwrap()
            .to_string()
            .contains("transcription continuity is unconfirmed")
    );
    assert_eq!(
        result
            .confirmed
            .segments
            .iter()
            .map(|x| x.text.as_str())
            .collect::<Vec<_>>(),
        ["First marker.", "Second marker."]
    );
    assert_eq!(server.observed.lock().unwrap().setups, 3);
}

#[test]
fn caller_deadline_precedes_long_missing_receipt_wait() {
    let server = server(Mode::RotationAudio {
        second_final: None,
        go_away: true,
        terminal: RotationTerminal::Quiet,
        second_warning: false,
    });
    let backend = GeminiLiveTranscribe::new(
        config(&server.url)
            .with_timeout(Duration::from_secs(1))
            .with_finish_quiet(Duration::from_millis(30)),
        CloudRuntime::owned(1).unwrap(),
    )
    .unwrap();
    let engine = AsrEngine::new(backend);
    let session = engine
        .start(speechkit::SampleRate::HZ_16000, options(), secs(3))
        .unwrap();
    let mut updates = session.updates();
    let mut observed = Vec::new();
    session
        .push(rotation_samples(&rotation_marker(true)), secs(3))
        .unwrap();
    wait_for_transcript_update(&mut updates, &mut observed, true);
    session
        .push(rotation_samples(&rotation_marker(false)), secs(3))
        .unwrap();
    assert!(eventually(Duration::from_secs(2), || server
        .observed
        .lock()
        .unwrap()
        .rotation_wire
        .get(1)
        .is_some_and(|x| x.len() == 2)));
    let result = session.finish(Duration::from_millis(100)).unwrap_err();
    assert!(matches!(result.error, SpeechError::DeadlineExceeded));
    assert_eq!(result.confirmed.segments.len(), 1);
    assert!(eventually(Duration::from_secs(3), || engine
        .active_sessions()
        == 0));
    assert!(eventually(Duration::from_secs(2), || server
        .closed
        .load(Ordering::SeqCst)
        == 2));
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
    assert!(message.contains("RESOURCE_EXHAUSTED"), "{message}");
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
    // The generic 100-round slot test uses a deterministic immediate local
    // peer; default finishing quiet is covered separately by delayed-final tests.
    run_asr_contract(|| {
        AsrEngine::new(
            GeminiLiveTranscribe::new(
                config(&server.url).with_finish_quiet(Duration::from_millis(100)),
                runtime.clone(),
            )
            .unwrap(),
        )
    });
}

/// Only a real key can answer whether the live service confirms a
/// setup, finalizes on `audioStreamEnd`, and sends interim hypotheses.
/// Observed from the real service: JSON in binary frames, a final and
/// generation-complete per segment, `voiceActivity` with audio
/// offsets, and no answer at all to silence.
#[test]
#[ignore = "needs GEMINI_API_KEY and network"]
fn live_gemini_live_transcribe() {
    // These tests are ignored by default. Explicit selection must never
    // report success without exercising the service.
    let key = std::env::var("GEMINI_API_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .expect("explicit Gemini live test requires GEMINI_API_KEY");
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
