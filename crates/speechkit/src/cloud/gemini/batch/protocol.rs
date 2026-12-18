//! The wire format of Gemini batch transcription: pure functions, with
//! no I/O.

use base64::Engine as _;
use serde_json::{Value, json};

use crate::SpeechError;
use crate::cloud::http::endpoint_for;

/// The backend name used in errors.
pub(crate) const BACKEND: &str = "gemini-transcribe";

/// The most custom-vocabulary terms a request accepts.
pub(crate) const MAX_HINTS: usize = 1_000;

fn protocol(message: impl Into<String>) -> SpeechError {
    SpeechError::backend(BACKEND, false, message.into())
}

/// `{base_url}/interactions`, under the same rules as the other cloud
/// endpoints.
///
/// # Errors
///
/// [`SpeechError::InvalidInput`] if the root is not a plain http(s) API
/// root.
pub(crate) fn interactions_endpoint(base_url: &str) -> Result<reqwest::Url, SpeechError> {
    endpoint_for(base_url, "interactions")
}

/// The JSON body of one transcription request: the audio as inline
/// base64 WAV, with the transcription config the options ask for. An
/// empty `language_codes` is omitted, which the service reads as
/// automatic detection, and the default `verbatim` mode is omitted too.
pub(crate) fn request_body(
    model: &str,
    wav: &[u8],
    language: Option<&str>,
    hints: &[String],
    smart: bool,
) -> Vec<u8> {
    let mut config = serde_json::Map::new();
    if let Some(language) = language {
        config.insert("language_codes".into(), json!([language]));
    }
    if !hints.is_empty() {
        config.insert("custom_vocabulary".into(), json!(hints));
    }
    if smart {
        config.insert("mode".into(), json!("smart"));
    }
    // Stateless: the Interactions API stores interaction objects by
    // default, audio included.
    let mut body = json!({
        "model": model,
        "store": false,
        "input": [{
            "type": "audio",
            "data": base64::engine::general_purpose::STANDARD.encode(wav),
            "mime_type": "audio/wav",
        }],
    });
    if !config.is_empty() {
        body["generation_config"] = json!({ "transcription_config": config });
    }
    body.to_string().into_bytes()
}

/// The transcript of a successful Interactions response: `output_text`
/// when present, otherwise the text blocks of its steps, joined with a
/// newline. Silence transcribes to an empty string. Word annotations,
/// when the service sends them, are ignored: this backend reports no
/// timestamps or speaker labels.
///
/// # Errors
///
/// A non-retryable backend error if the body is not JSON, reports a
/// failure, or carries neither field.
pub(crate) fn parse_text(body: &[u8]) -> Result<String, SpeechError> {
    let value: Value =
        serde_json::from_slice(body).map_err(|_| protocol("the response is not valid JSON"))?;
    if value.get("error").is_some() {
        return Err(protocol("the service reported an error"));
    }
    match value["status"].as_str() {
        None | Some("completed") => {}
        Some("failed") => return Err(protocol("the transcription failed")),
        Some(other) => {
            let other: String = other
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .take(32)
                .collect();
            return Err(protocol(format!("the response status is {other}")));
        }
    }
    if let Some(text) = value["output_text"].as_str() {
        return Ok(text.trim().to_owned());
    }
    let Some(steps) = value["steps"].as_array() else {
        return Err(protocol("the response has no text"));
    };
    let mut parts = Vec::new();
    for step in steps {
        collect_text(&step["content"], &mut parts);
    }
    Ok(parts.join("\n"))
}

fn collect_text(value: &Value, parts: &mut Vec<String>) {
    match value {
        Value::Object(object) => {
            if object.get("type").and_then(Value::as_str) == Some("text")
                && let Some(text) = object.get("text").and_then(Value::as_str)
                && !text.trim().is_empty()
            {
                parts.push(text.trim().to_owned());
            }
            for nested in object.values() {
                collect_text(nested, parts);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_text(item, parts);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(interactions_endpoint("ftp://x/v1beta").is_err());
    }

    #[test]
    fn bodies_name_every_field() {
        let hints = vec!["speechkit".to_owned()];
        let body: Value = serde_json::from_slice(&request_body(
            "gemini-transcribe-1",
            &[1, 2, 3],
            Some("ru-RU"),
            &hints,
            false,
        ))
        .unwrap();
        assert_eq!(body["model"], "gemini-transcribe-1");
        assert_eq!(body["store"], false, "interactions are not stored");
        assert_eq!(body["input"][0]["type"], "audio");
        assert_eq!(body["input"][0]["mime_type"], "audio/wav");
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(body["input"][0]["data"].as_str().unwrap())
                .unwrap(),
            [1, 2, 3]
        );
        let config = &body["generation_config"]["transcription_config"];
        assert_eq!(config["language_codes"], json!(["ru-RU"]));
        assert_eq!(config["custom_vocabulary"], json!(["speechkit"]));
        assert!(config.get("mode").is_none(), "verbatim is the default");

        let smart: Value =
            serde_json::from_slice(&request_body("m", &[], None, &[], true)).unwrap();
        assert_eq!(
            smart["generation_config"]["transcription_config"]["mode"],
            "smart"
        );
        let bare: Value =
            serde_json::from_slice(&request_body("m", &[], None, &[], false)).unwrap();
        assert!(bare.get("generation_config").is_none());
    }

    #[test]
    fn texts_come_from_output_text_or_steps() {
        assert_eq!(
            parse_text(br#"{"output_text":" hello "}"#.as_ref()).unwrap(),
            "hello"
        );
        let steps = br#"{"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":" first "}]},{"type":"model_output","content":[{"type":"text","text":"second"}]}]}"#;
        assert_eq!(parse_text(steps).unwrap(), "first\nsecond");
        // Word annotations ride along in verbatim mode and change nothing.
        let annotated = br#"{"steps":[{"content":[{"type":"text","text":"hi","annotations":[{"type":"word_info","text":"hi","speaker":"spk:0"}]}]}]}"#;
        assert_eq!(parse_text(annotated).unwrap(), "hi");
    }

    #[test]
    fn silence_is_an_empty_transcript() {
        assert_eq!(parse_text(br#"{"output_text":"  "}"#).unwrap(), "");
        assert_eq!(parse_text(br#"{"steps":[]}"#).unwrap(), "");
    }

    #[test]
    fn bad_bodies_are_errors() {
        for body in [
            b"nope".as_slice(),
            br#"{"error":{"code":400}}"#.as_slice(),
            br#"{"status":"failed"}"#.as_slice(),
            // An unfinished status is not a success, even with text.
            br#"{"status":"incomplete","output_text":"hi"}"#.as_slice(),
            br"{}".as_slice(),
        ] {
            assert!(
                parse_text(body).is_err(),
                "{}",
                String::from_utf8_lossy(body)
            );
        }
    }
}
