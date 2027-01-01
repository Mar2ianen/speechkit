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

/// Extract the transcript from typed model output text blocks, joined with
/// a newline. A wordless model output can omit content. Metadata and word
/// annotations do not affect the transcript.
///
/// # Errors
/// Invalid response envelopes and malformed consumed text are non-retryable backend errors.
pub(crate) fn parse_text(body: &[u8]) -> Result<String, SpeechError> {
    let value: Value =
        serde_json::from_slice(body).map_err(|_| protocol("the response is not valid JSON"))?;
    super::super::check_response_status(&value, BACKEND, "the transcription failed")?;
    let steps = value.get("steps");
    if steps.is_none() {
        // Observed completed stateless speech-free interactions can omit
        // all output fields. Keep the existing envelope check.
        if completed_without_output(&value) {
            return Ok(String::new());
        }
        return Err(protocol("the response has no text"));
    }
    let mut parts = Vec::new();
    super::super::visit_output_blocks(steps, BACKEND, |block, kind| {
        if kind == "text" {
            let text = block["text"]
                .as_str()
                .ok_or_else(|| protocol("invalid text block"))?;
            if !text.trim().is_empty() {
                parts.push(text.trim().to_owned());
            }
        }
        Ok(())
    })?;
    Ok(parts.join("\n"))
}

fn completed_without_output(value: &Value) -> bool {
    value["object"].as_str() == Some("interaction")
        && value["status"].as_str() == Some("completed")
        && value["model"]
            .as_str()
            .is_some_and(|model| !model.trim().is_empty())
        && value["usage"].as_object().is_some_and(|usage| {
            let Some(input) = usage.get("total_input_tokens").and_then(Value::as_u64) else {
                return false;
            };
            ["total_output_tokens", "total_thought_tokens"]
                .iter()
                .all(|field| {
                    usage
                        .get(*field)
                        .is_none_or(|tokens| tokens.as_u64() == Some(0))
                })
                && usage
                    .get("total_tokens")
                    .is_none_or(|tokens| tokens.as_u64() == Some(input))
        })
        && [
            "steps",
            "output_text",
            "outputs",
            "output",
            "response",
            "interaction",
            "transcript",
            "transcription",
        ]
        .iter()
        .all(|field| value.get(field).is_none())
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
    fn text_comes_only_from_typed_model_output() {
        let steps=br#"{"status":"completed","output_text":"ignored","steps":[
            {"type":"user_input"},{"type":"tool_output","content":null},
            {"content":[{"type":"text","text":"legacy"}]},
            {"type":"model_output","content":[{"type":"text","text":" first ","annotations":null},{"type":"metadata","nested":{"type":"text","text":"ignored"}}]},
            {"type":"model_output","content":[{"type":"text","text":"second"}]}
        ]}"#;
        assert_eq!(parse_text(steps).unwrap(), "first\nsecond");
        assert!(parse_text(br#"{"output_text":"unsupported"}"#).is_err());
        assert_eq!(
            parse_text(br#"{"steps":[{"content":[{"type":"text","text":"legacy"}]}]}"#).unwrap(),
            ""
        );
    }
    #[test]
    fn wordless_steps_are_silence_even_with_unrelated_metadata() {
        for body in [
            br#"{"steps":[]}"#.as_slice(),
            br#"{"steps":[{"type":"model_output","content":[]}]}"#,
            br#"{"status":"completed","steps":[{"type":"model_output"}]}"#,
            br#"{"steps":[{"type":"model_output","content":[{"type":"text","text":" "}]}]}"#,
            br#"{"steps":[{"type":"user_input","content":null},{"type":"model_output"}],"usage":{"total_output_tokens":2}}"#,
        ] {assert_eq!(parse_text(body).unwrap(),"","{}",String::from_utf8_lossy(body));}
    }
    #[test]
    fn malformed_consumed_text_is_not_silence() {
        for body in [
            br#"{"steps":[{"type":"model_output","content":[{"type":"text","text":null}]}]}"#.as_slice(),
            br#"{"steps":[{"type":"model_output","content":[{"type":"text"}]}]}"#,
            br#"{"steps":[{"type":"model_output","content":[{"type":"text","text":7}]}]}"#,
            br#"{"steps":[{"type":"model_output","content":[{"type":"text","text":"ok"},{"type":"text","text":null}]}]}"#,
            br#"{"steps":[{"type":"model_output","content":null}]}"#,
            br#"{"steps":[{"type":"model_output","content":{}}]}"#,
            br#"{"steps":null}"#,
        ] {assert!(parse_text(body).is_err(),"{}",String::from_utf8_lossy(body));}
    }

    #[test]
    fn completed_stateless_interaction_without_output_is_silence() {
        // Real service returns a completed interaction envelope without steps
        // or output_text for some speech-free audio. The ID is omitted for
        // store:false. The usage field can omit zero-valued counters.
        for usage in [
            json!({"total_input_tokens": 9}),
            json!({"total_input_tokens": 9, "total_output_tokens": 0, "total_tokens": 9}),
        ] {
            let response = json!({"object": "interaction", "status": "completed",
                "model": "gemini-transcribe-1", "usage": usage});
            assert_eq!(
                parse_text(&serde_json::to_vec(&response).unwrap()).unwrap(),
                ""
            );
        }
        // An omitted output is not enough by itself: reject incomplete or
        // malformed envelopes and positive output counts with missing payload.
        let envelope = json!({"object": "interaction", "status": "completed",
            "model": "gemini-transcribe-1", "usage": {"total_input_tokens":9}});
        for (field, bad) in [
            ("object", json!("other")),
            ("status", json!("incomplete")),
            ("status", json!("failed")),
            ("model", json!("")),
            ("model", json!("  ")),
            ("model", Value::Null),
            ("usage", Value::Null),
            ("usage", json!({})),
            ("usage", json!({"unknown_counter": 0})),
            ("usage", json!({"total_input_tokens": -1})),
            (
                "usage",
                json!({"total_input_tokens": 9, "total_output_tokens": 1}),
            ),
            (
                "usage",
                json!({"total_input_tokens": 9, "total_output_tokens": "0"}),
            ),
            (
                "usage",
                json!({"total_input_tokens": 9, "total_thought_tokens": 1}),
            ),
            (
                "usage",
                json!({"total_input_tokens": 9, "total_tokens": 10}),
            ),
            ("steps", Value::Null),
            ("steps", json!({})),
            ("output_text", Value::Null),
            ("outputs", json!([{"type":"text","text":"unexpected"}])),
            ("response", json!({"text":"unexpected"})),
            ("output", json!({"text":"unexpected"})),
            ("interaction", json!({"steps":[]})),
            ("transcript", json!("unexpected")),
            ("transcription", json!({"text":"unexpected"})),
            ("error", json!({"code":400})),
        ] {
            let mut response = envelope.clone();
            response[field] = bad;
            assert!(
                parse_text(&serde_json::to_vec(&response).unwrap()).is_err(),
                "{field}"
            );
        }
        // A normal text-bearing response continues through the old path,
        // even with a nonzero output count.
        let mut with_words = envelope.clone();
        with_words["usage"]["total_output_tokens"] = json!(2);
        with_words["steps"] =
            json!([{"type":"model_output","content":[{"type":"text","text":"hello"}]}]);
        assert_eq!(
            parse_text(&serde_json::to_vec(&with_words).unwrap()).unwrap(),
            "hello"
        );
        for field in ["object", "status", "model", "usage"] {
            let mut response = envelope.clone();
            response.as_object_mut().unwrap().remove(field);
            assert!(
                parse_text(&serde_json::to_vec(&response).unwrap()).is_err(),
                "missing {field}"
            );
        }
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
