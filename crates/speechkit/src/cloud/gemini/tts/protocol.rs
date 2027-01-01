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
/// block of typed model output steps, decoded and joined in order.
///
/// # Errors
///
/// A non-retryable backend error if the body is not JSON, reports a
/// failure, carries no decoded audio bytes, contains invalid base64, or
/// declares audio incompatible with the requested mono PCM format.
pub(crate) fn parse_audio(body: &[u8], sample_rate_hz: u32) -> Result<Vec<u8>, SpeechError> {
    let value: Value =
        serde_json::from_slice(body).map_err(|_| protocol("the response is not valid JSON"))?;
    super::super::check_response_status(&value, BACKEND, "the synthesis failed")?;
    let mut pcm = Vec::new();
    super::super::visit_output_blocks(value.get("steps"), BACKEND, |block, kind| {
        if kind == "audio" {
            // Fields of actual output, if present, must match the requested
            // mono PCM16 format. Do not silently misinterpret the bytes.
            if block
                .get("sample_rate")
                .is_some_and(|v| v.as_u64() != Some(u64::from(sample_rate_hz)))
            {
                return Err(protocol(
                    "response audio sample rate differs from the request",
                ));
            }
            if block.get("channels").is_some_and(|v| v.as_u64() != Some(1)) {
                return Err(protocol("response audio is not mono"));
            }
            if block.get("mime_type").is_some_and(|v| {
                !v.as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("audio/l16"))
            }) {
                return Err(protocol("response audio format differs from the request"));
            }
            if block.get("data").is_none() && block.get("uri").is_none() {
                return Err(protocol("audio block has neither data nor URI"));
            }
            let data = block["data"]
                .as_str()
                .ok_or_else(|| protocol("the response audio is not base64"))?;
            base64::engine::general_purpose::STANDARD
                .decode_vec(data, &mut pcm)
                .map_err(|_| protocol("the response audio is not base64"))?;
        }
        Ok(())
    })?;
    // Empty blocks are harmless alongside nonempty audio, but an entirely
    // empty response is not a successful synthesis.
    if pcm.is_empty() {
        return Err(protocol("the response has no audio"));
    }
    Ok(pcm)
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
        assert_eq!(parse_audio(body.as_bytes(), 24_000).unwrap(), [1, 2, 3]);
        for body in [br#"{"steps":[]}"#.as_slice(),
            br#"{"status":"incomplete","steps":[{"type":"model_output","content":[{"type":"audio","data":"AQI="}]}]}"#,
            br#"{"steps":[{"type":"model_output","content":[{"type":"audio","data":"!!"}]}]}"#,
            br#"{"error":{"code":400}}"#,b"nope"]{
            assert!(parse_audio(body,24_000).is_err());
        }
    }
    #[test]
    fn typed_output_only_and_matching_audio_format() {
        let body=br#"{"steps":[{"type":"user_input","content":[{"type":"audio","data":"!!"}]},
            {"content":[{"type":"audio","data":"AA=="}]},
            {"type":"model_output","content":[{"type":"text","text":null},{"type":"metadata","nested":{"type":"audio","data":"AA=="}},{"type":"audio","data":"AQI=","sample_rate":16000,"channels":1,"mime_type":"audio/l16"}]}]}"#;
        assert_eq!(parse_audio(body, 16_000).unwrap(), [1, 2]);
        assert!(parse_audio(body, 24_000).is_err());
        for body in [
            br#"{"steps":[{"content":[{"type":"audio","data":"AQI="}]}]}"#.as_slice(),
            br#"{"steps":[{"type":"model_output","content":[{"type":"audio","uri":"http://127.0.0.1:9/no-inline"}]}]}"#,
            br#"{"steps":[{"type":"model_output","content":null}]}"#,
            br#"{"steps":[{"type":"model_output","content":[{"type":"audio","data":"AQI="},{"type":"audio","data":null}]}]}"#,
        ]{assert!(parse_audio(body,24_000).is_err());}
        for (field, bad) in [
            ("sample_rate", json!(48000)),
            ("sample_rate", json!("24000")),
            ("channels", json!(2)),
            ("channels", Value::Null),
            ("mime_type", json!("audio/mp3")),
            ("mime_type", Value::Null),
        ] {
            let mut block = json!({"type":"audio","data":"AQI="});
            block[field] = bad;
            let response = json!({"steps":[{"type":"model_output","content":[block]}]});
            assert!(
                parse_audio(&serde_json::to_vec(&response).unwrap(), 24_000).is_err(),
                "{response}"
            );
        }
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
