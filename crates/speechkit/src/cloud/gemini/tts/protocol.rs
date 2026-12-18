//! Pure functions for Gemini speech synthesis: the endpoint, the
//! request body, and the audio of a response.

use base64::Engine as _;
use serde_json::{Value, json};

use crate::SpeechError;
use crate::cloud::http::endpoint_for;

/// The backend name in errors and logs.
pub(crate) const BACKEND: &str = "gemini-speech";

fn protocol(message: impl Into<String>) -> SpeechError {
    SpeechError::backend(BACKEND, false, message.into())
}

/// `{base_url}/interactions`, under the same rules as the other cloud
/// endpoints.
///
/// # Errors
///
/// [`SpeechError::InvalidInput`] for a URL that is not a plain http(s)
/// API root.
pub(crate) fn interactions_endpoint(base_url: &str) -> Result<reqwest::Url, SpeechError> {
    endpoint_for(base_url, "interactions")
}

/// The JSON body of one synthesis request. The audio is asked for as
/// headerless 16-bit PCM, so every chunk of a session is one unary
/// request whose bytes feed the session directly.
pub(crate) fn request_body(model: &str, voice: &str, text: &str, sample_rate_hz: u32) -> Vec<u8> {
    // Stateless: the Interactions API stores interaction objects by
    // default, synthesized text included.
    let body = json!({
        "model": model,
        "store": false,
        "input": [{
            "type": "user_input",
            "content": [{ "type": "text", "text": text }],
        }],
        "response_format": {
            "type": "audio",
            "mime_type": "audio/l16",
            "sample_rate": sample_rate_hz,
        },
        "generation_config": {
            "speech_config": [{ "voice": voice }],
        },
    });
    body.to_string().into_bytes()
}

/// The PCM bytes of a successful Interactions response: every audio
/// block of its steps, decoded and joined in order.
///
/// # Errors
///
/// A non-retryable backend error if the body is not JSON, reports a
/// failure, carries no audio, or carries audio that is not base64.
pub(crate) fn parse_audio(body: &[u8]) -> Result<Vec<u8>, SpeechError> {
    let value: Value =
        serde_json::from_slice(body).map_err(|_| protocol("the response is not valid JSON"))?;
    if value.get("error").is_some() {
        return Err(protocol("the service reported an error"));
    }
    match value["status"].as_str() {
        None | Some("completed") => {}
        Some("failed") => return Err(protocol("the synthesis failed")),
        Some(other) => {
            let other: String = other
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .take(32)
                .collect();
            return Err(protocol(format!("the response status is {other}")));
        }
    }
    let mut pcm = Vec::new();
    let mut blocks = 0_usize;
    if let Some(steps) = value["steps"].as_array() {
        for step in steps {
            collect_audio(&step["content"], &mut pcm, &mut blocks)?;
        }
    }
    if blocks == 0 {
        return Err(protocol("the response has no audio"));
    }
    Ok(pcm)
}

fn collect_audio(value: &Value, pcm: &mut Vec<u8>, blocks: &mut usize) -> Result<(), SpeechError> {
    match value {
        Value::Object(object) => {
            if object.get("type").and_then(Value::as_str) == Some("audio") {
                let data = object["data"].as_str();
                let bytes = data
                    .and_then(|data| base64::engine::general_purpose::STANDARD.decode(data).ok())
                    .ok_or_else(|| protocol("the response audio is not base64"))?;
                pcm.extend_from_slice(&bytes);
                *blocks += 1;
                return Ok(());
            }
            for nested in object.values() {
                collect_audio(nested, pcm, blocks)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                collect_audio(item, pcm, blocks)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bodies_name_every_field() {
        let body: Value = serde_json::from_slice(&request_body(
            "gemini-3.8-flash-tts",
            "Kore",
            "Hi \"there\"",
            24_000,
        ))
        .unwrap();
        assert_eq!(body["model"], "gemini-3.8-flash-tts");
        assert_eq!(body["store"], false, "interactions are not stored");
        assert_eq!(body["input"][0]["type"], "user_input");
        assert_eq!(body["input"][0]["content"][0]["text"], "Hi \"there\"");
        assert_eq!(body["response_format"]["mime_type"], "audio/l16");
        assert_eq!(body["response_format"]["sample_rate"], 24_000);
        assert_eq!(
            body["generation_config"]["speech_config"][0]["voice"],
            "Kore"
        );
    }

    #[test]
    fn audio_blocks_join_in_order() {
        let bytes = |raw: &[u8]| base64::engine::general_purpose::STANDARD.encode(raw);
        let body = format!(
            r#"{{"status":"completed","steps":[{{"type":"model_output","content":[{{"type":"audio","data":"{}"}}]}},{{"type":"model_output","content":[{{"type":"audio","data":"{}"}}]}}]}}"#,
            bytes(&[1, 2]),
            bytes(&[3])
        );
        assert_eq!(parse_audio(body.as_bytes()).unwrap(), [1, 2, 3]);
        assert!(parse_audio(br#"{"steps":[]}"#).is_err());
        // An unfinished status is not a success, even with audio.
        let unfinished = format!(
            r#"{{"status":"incomplete","steps":[{{"content":[{{"type":"audio","data":"{}"}}]}}]}}"#,
            bytes(&[1, 2])
        );
        assert!(parse_audio(unfinished.as_bytes()).is_err());
        assert!(parse_audio(br#"{"steps":[{"content":[{"type":"audio","data":"!!"}]}]}"#).is_err());
        assert!(parse_audio(br#"{"error":{"code":400}}"#).is_err());
        assert!(parse_audio(b"nope").is_err());
    }

    #[test]
    fn endpoints() {
        assert_eq!(
            interactions_endpoint("https://generativelanguage.googleapis.com/v1beta/")
                .unwrap()
                .as_str(),
            "https://generativelanguage.googleapis.com/v1beta/interactions"
        );
        assert!(
            interactions_endpoint("https://generativelanguage.googleapis.com/v1beta/interactions")
                .is_err()
        );
    }
}
