//! Live API events: pure encoding and decoding.

use std::{fmt::Write as _, time::Duration};

use base64::Engine as _;
use serde_json::{Value, json};

use crate::{SpeechError, audio::pcm16_bytes};

/// The backend name used in errors.
pub(crate) const BACKEND: &str = "gemini-live";

/// The most custom-vocabulary terms a setup accepts.
pub(crate) const MAX_HINTS: usize = 1_000;

/// The `setup` message that opens a transcription session. Verbatim
/// mode is the default and is left implicit; smart mode's finalized
/// text replaces the whole session transcript, which cannot be reported
/// as segments, so this backend never asks for it.
pub(crate) fn setup_message(model: &str, language: Option<&str>, hints: &[String]) -> Value {
    let mut transcription = serde_json::Map::new();
    let codes = match language {
        Some(language) => json!([language]),
        None => json!([]),
    };
    transcription.insert("languageCodes".into(), codes);
    if !hints.is_empty() {
        transcription.insert("customVocabulary".into(), json!(hints));
    }
    json!({
        "setup": {
            "model": format!("models/{model}"),
            "generationConfig": {
                "responseModalities": ["TEXT"],
            },
            "inputAudioTranscription": transcription,
        },
    })
}

/// `realtimeInput` with one chunk of 16 kHz samples.
pub(crate) fn audio_message(samples: &[f32]) -> (Value, bool) {
    let pcm = pcm16_bytes(samples);
    // Observe the actual quantized PCM; nonzero is not a speech detector.
    let nonzero = pcm.iter().any(|byte| *byte != 0);
    let audio = base64::engine::general_purpose::STANDARD.encode(pcm);
    (
        json!({"realtimeInput":{"audio":{"data": audio,"mimeType":"audio/pcm;rate=16000"}}}),
        nonzero,
    )
}

/// `realtimeInput` asking the service to finalize the speech in flight.
pub(crate) fn audio_stream_end() -> Value {
    json!({ "realtimeInput": { "audioStreamEnd": true } })
}

/// One thing a server message says. A message can carry several: an
/// interim hypothesis, then a final transcript, then the end of its
/// generation.
#[derive(Debug)]
pub(crate) enum Event {
    /// The setup took effect; the connection is ready for audio.
    SetupComplete,
    /// A speculative transcript of the speech in flight, replacing the
    /// earlier interim text of its utterance.
    Interim(String),
    /// A final input transcript receipt. Empty only when the text field
    /// explicitly contains a string of length zero.
    Final(String),
    /// Model-output generation completed, not an input transcript ACK.
    GenerationComplete,
    /// Model-output turn completed, not an input transcript ACK.
    TurnComplete,
    /// Server VAD found speech starting at this offset in the audio
    /// sent on this connection.
    ActivityStarted(Duration),
    /// Server VAD found speech ending at this offset.
    ActivityEnded(Duration),
    /// The service will close this connection soon.
    GoAway,
    /// A server error.
    Error(SpeechError),
}

/// A duration string such as `"4.640s"`.
fn offset(value: &Value) -> Option<Duration> {
    let text = value.as_str()?.strip_suffix('s')?;
    let seconds: f64 = text.parse().ok()?;
    Duration::try_from_secs_f64(seconds).ok()
}

/// Decodes one server message into the events it carries, in order.
/// Unknown fields are ignored.
pub(crate) fn parse(value: &Value) -> Vec<Event> {
    let mut events = Vec::new();
    if value.get("setupComplete").is_some() {
        events.push(Event::SetupComplete);
    }
    if value.get("goAway").is_some() {
        events.push(Event::GoAway);
    }
    if let Some(error) = value.get("error") {
        let code = error["code"]
            .as_u64()
            .filter(|code| (100..=599).contains(code));
        let status = match error["status"].as_str() {
            Some("RESOURCE_EXHAUSTED") => Some("RESOURCE_EXHAUSTED"),
            Some("UNAVAILABLE") => Some("UNAVAILABLE"),
            Some("INVALID_ARGUMENT") => Some("INVALID_ARGUMENT"),
            Some("UNAUTHENTICATED") => Some("UNAUTHENTICATED"),
            Some("PERMISSION_DENIED") => Some("PERMISSION_DENIED"),
            _ => None,
        };
        let retryable = code.is_some_and(|code| code == 408 || code == 429 || code >= 500)
            || matches!(status, Some("RESOURCE_EXHAUSTED" | "UNAVAILABLE"));
        // Never echo arbitrary server text, which can reflect credentials.
        let mut detail = "the server reported an error".to_owned();
        if let Some(code) = code {
            let _ = write!(detail, " (code {code})");
        }
        if let Some(status) = status {
            detail.push(' ');
            detail.push_str(status);
        }
        events.push(Event::Error(SpeechError::backend(
            BACKEND, retryable, detail,
        )));
        return events;
    }
    if let Some(activity) = value.get("voiceActivity") {
        match (activity["type"].as_str(), offset(&activity["audioOffset"])) {
            (Some("ACTIVITY_START"), Some(at)) => events.push(Event::ActivityStarted(at)),
            (Some("ACTIVITY_END"), Some(at)) => events.push(Event::ActivityEnded(at)),
            _ => {}
        }
    }
    let Some(content) = value.get("serverContent") else {
        return events;
    };
    if let Some(text) = content["interimInputTranscription"]["text"].as_str() {
        events.push(Event::Interim(text.to_owned()));
    }
    if let Some(finalized) = content.get("inputTranscription") {
        // A missing, null, or non-string text is not an explicit
        // empty transcript. Never use it to retire a pending hypothesis.
        // Do not echo arbitrary provider values in a protocol error.
        let Some(text) = finalized.get("text").and_then(Value::as_str) else {
            events.push(Event::Error(SpeechError::backend(
                BACKEND,
                false,
                "the server sent an input transcription without string text",
            )));
            return events;
        };
        events.push(Event::Final(text.to_owned()));
    }
    if content["generationComplete"].as_bool() == Some(true) {
        events.push(Event::GenerationComplete);
    }
    if content["turnComplete"].as_bool() == Some(true) {
        events.push(Event::TurnComplete);
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_setup_and_audio() {
        let hints = vec!["speechkit".to_owned()];
        let setup = setup_message("gemini-transcribe-live-1", Some("ru-RU"), &hints);
        assert_eq!(setup["setup"]["model"], "models/gemini-transcribe-live-1");
        assert_eq!(
            setup["setup"]["generationConfig"]["responseModalities"],
            json!(["TEXT"])
        );
        let transcription = &setup["setup"]["inputAudioTranscription"];
        assert_eq!(transcription["languageCodes"], json!(["ru-RU"]));
        assert_eq!(transcription["customVocabulary"], json!(["speechkit"]));

        let automatic = setup_message("m", None, &[]);
        assert_eq!(
            automatic["setup"]["inputAudioTranscription"]["languageCodes"],
            json!([])
        );
        assert!(
            automatic["setup"]["inputAudioTranscription"]
                .get("customVocabulary")
                .is_none()
        );

        let (audio, nonzero) = audio_message(&[0.5]);
        assert!(nonzero);
        assert!(!audio_message(&[0.0, 0.000_001, -0.000_001]).1);
        assert_eq!(
            audio["realtimeInput"]["audio"]["mimeType"],
            "audio/pcm;rate=16000"
        );
        assert_eq!(audio["realtimeInput"]["audio"]["data"], "AEA=");
        assert_eq!(audio_stream_end()["realtimeInput"]["audioStreamEnd"], true);
    }

    #[test]
    fn offsets_outside_duration_range_are_ignored() {
        for value in ["1e100s", "-1s", "NaNs", "infs"] {
            assert!(offset(&json!(value)).is_none());
        }
    }

    #[test]
    fn malformed_present_final_is_a_protocol_error_not_an_empty_final() {
        for malformed in [
            json!({}),
            json!({"text": null}),
            json!({"text": 12}),
            json!({"text": false}),
            json!({"text": ["unexpected"]}),
            json!({"text": {"unexpected": "value"}}),
            json!(null),
            json!("not an object"),
        ] {
            let events = parse(&json!({
                "serverContent": {
                    "inputTranscription": malformed,
                    "generationComplete": true,
                    "turnComplete": true
                }
            }));
            assert!(matches!(
                &events[..],
                [Event::Error(error)]
                    if !error.retryable()
                        && std::error::Error::source(error).unwrap().to_string()
                            == "the server sent an input transcription without string text"
            ));
        }
        let absent = parse(&json!({"serverContent": {"generationComplete": true}}));
        assert!(matches!(&absent[..], [Event::GenerationComplete]));
        // Malformed optional interim receipts do not create or retire an ID.
        for malformed in [json!({}), json!({"text": null}), json!({"text": 12})] {
            let events = parse(&json!({"serverContent": {"interimInputTranscription": malformed}}));
            assert!(events.is_empty());
        }
    }

    #[test]
    fn decodes_server_messages() {
        let parse_str = |s: &str| parse(&serde_json::from_str(s).unwrap());
        assert!(matches!(
            parse_str(r#"{"setupComplete":{}}"#)[..],
            [Event::SetupComplete]
        ));
        assert!(matches!(
            parse_str(r#"{"goAway":{"timeLeft":"30s"}}"#)[..],
            [Event::GoAway]
        ));
        let both = parse_str(
            r#"{"serverContent":{"inputTranscription":{"text":"hi."},"generationComplete":true}}"#,
        );
        assert!(
            matches!(&both[..], [Event::Final(text), Event::GenerationComplete] if text == "hi.")
        );
        let activity =
            parse_str(r#"{"voiceActivity":{"type":"ACTIVITY_START","audioOffset":"0.320s"}}"#);
        assert!(
            matches!(&activity[..], [Event::ActivityStarted(at)] if *at == Duration::from_millis(320))
        );
        let ended =
            parse_str(r#"{"voiceActivity":{"type":"ACTIVITY_END","audioOffset":"4.640s"}}"#);
        assert!(
            matches!(&ended[..], [Event::ActivityEnded(at)] if *at == Duration::from_millis(4_640))
        );
        // A malformed offset is ignored, not fatal.
        assert!(
            parse_str(r#"{"voiceActivity":{"type":"ACTIVITY_START","audioOffset":"soon"}}"#)
                .is_empty()
        );
        let interim = parse_str(r#"{"serverContent":{"interimInputTranscription":{"text":"he"}}}"#);
        assert!(matches!(&interim[..], [Event::Interim(text)] if text == "he"));
        // An explicitly empty string is distinct from an absent field.
        let cleared = parse_str(r#"{"serverContent":{"inputTranscription":{"text":""}}}"#);
        assert!(matches!(&cleared[..], [Event::Final(text)] if text.is_empty()));
        assert!(parse_str(r#"{"usageMetadata":{"totalTokenCount":3}}"#).is_empty());
        assert!(parse_str(r#"{"serverContent":{"interrupted":true}}"#).is_empty());

        let limited = parse_str(
            r#"{"error":{"code":429,"message":"slow down","status":"RESOURCE_EXHAUSTED"}}"#,
        );
        assert!(
            matches!(&limited[..], [Event::Error(error)] if error.retryable()),
            "{limited:?}"
        );
        let bad = parse_str(r#"{"error":{"code":400,"message":"bad setup"}}"#);
        assert!(matches!(&bad[..], [Event::Error(error)] if !error.retryable()));
    }
}
