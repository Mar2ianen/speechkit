//! Google Gemini speech services.

pub(crate) mod batch;
pub(crate) mod tts;

pub use batch::{GeminiTranscribe, GeminiTranscribeConfig};
pub use tts::{GeminiSpeech, GeminiSpeechConfig};

/// Validates the shared response envelope before either backend reads
/// output. Some observed successful legacy responses omit status.
fn check_response_status(
    value: &serde_json::Value,
    backend: &'static str,
    failed_message: &'static str,
) -> Result<(), crate::SpeechError> {
    let invalid = |message| crate::SpeechError::backend(backend, false, message);
    let response = value
        .as_object()
        .ok_or_else(|| invalid("invalid response envelope"))?;
    if response.contains_key("error") {
        return Err(invalid("the service reported an error"));
    }
    let Some(status) = response.get("status") else {
        return Ok(());
    };
    match status.as_str() {
        Some("completed") => Ok(()),
        Some("failed") => Err(invalid(failed_message)),
        Some(other) => Err(invalid(interaction_status_message(other))),
        None => Err(invalid("invalid response status")),
    }
}

/// Visit direct recognized content in the documented, typed model output
/// steps only. Optional content can be absent on a wordless interaction.
/// Unrelated steps, nested metadata, and unknown blocks are opaque; each
/// consumer validates the fields it actually uses. SDK `output_text` is not
/// a raw REST response field.
fn visit_output_blocks(
    steps: Option<&serde_json::Value>,
    backend: &'static str,
    mut visit: impl FnMut(&serde_json::Value, &str) -> Result<(), crate::SpeechError>,
) -> Result<(), crate::SpeechError> {
    use serde_json::Value;
    let invalid = |message| crate::SpeechError::backend(backend, false, message);
    let Some(steps) = steps else { return Ok(()) };
    let steps = steps
        .as_array()
        .ok_or_else(|| invalid("invalid response steps"))?;
    for step in steps {
        if step.get("type").and_then(Value::as_str) != Some("model_output") {
            continue;
        }
        let Some(content) = step.get("content") else {
            continue;
        };
        let content = content
            .as_array()
            .ok_or_else(|| invalid("invalid model output content"))?;
        for block in content {
            let Some(kind) = block.get("type").and_then(Value::as_str) else {
                continue;
            };
            if matches!(kind, "text" | "audio") {
                visit(block, kind)?;
            }
        }
    }
    Ok(())
}

/// The Gemini API root, the default endpoint of the HTTP backends.
pub(crate) const GEMINI_API: &str = "https://generativelanguage.googleapis.com/v1beta";

/// A Gemini HTTP client must treat its API-key header as sensitive so
/// request diagnostics redact it. Invalid header values never enter errors.
fn api_key_headers(
    api_key: &crate::Secret,
) -> Result<reqwest::header::HeaderMap, crate::SpeechError> {
    let mut value = reqwest::header::HeaderValue::from_str(api_key.expose()).map_err(|_| {
        crate::SpeechError::InvalidInput("the API key is not a valid HTTP header value".into())
    })?;
    value.set_sensitive(true);
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("x-goog-api-key", value);
    Ok(headers)
}

// Exact names, not filtered server text: even a syntactically valid
// arbitrary identifier could contain a reflected credential.
fn known_rpc_status(status: &str) -> bool {
    matches!(
        status,
        "CANCELLED"
            | "UNKNOWN"
            | "INVALID_ARGUMENT"
            | "DEADLINE_EXCEEDED"
            | "NOT_FOUND"
            | "ALREADY_EXISTS"
            | "PERMISSION_DENIED"
            | "RESOURCE_EXHAUSTED"
            | "FAILED_PRECONDITION"
            | "ABORTED"
            | "OUT_OF_RANGE"
            | "UNIMPLEMENTED"
            | "INTERNAL"
            | "UNAVAILABLE"
            | "DATA_LOSS"
            | "UNAUTHENTICATED"
    )
}

// Named codes documented by the Gemini Interactions API. Unknown values
// contribute no details; the actual HTTP status still identifies the error.
fn known_interaction_error_code(code: &str) -> bool {
    matches!(
        code,
        "invalid_request"
            | "failed_precondition"
            | "out_of_range"
            | "parameter_unknown"
            | "authentication"
            | "payment_required"
            | "permission_denied"
            | "not_found"
            | "model_not_found"
            | "already_exists"
            | "aborted"
            | "rate_limit_exceeded"
            | "quota_exceeded"
            | "too_many_requests"
            | "cancelled"
            | "api_error"
            | "unimplemented"
            | "service_unavailable"
            | "deadline_exceeded"
            | "safety"
            | "recitation"
            | "language"
            | "prohibited_content"
            | "spii"
            | "blocklist"
            | "image_safety"
            | "image_prohibited_content"
            | "image_recitation"
            | "image_other"
            | "content_blocked"
            | "malformed_function_call"
            | "malformed_tool_call"
            | "unexpected_tool_call"
            | "no_image"
            | "too_many_tool_calls"
            | "missing_thought_signature"
    )
}

/// The error for a non-success HTTP status, named `backend`. Only known
/// RPC statuses and documented Interactions error codes are reported;
/// no arbitrary server-provided string is included. Numeric body codes
/// are redundant with the actual HTTP status. 408, 429 and 5xx are retryable.
pub(crate) fn parse_error(backend: &str, status: u16, body: &[u8]) -> crate::SpeechError {
    let retryable = matches!(status, 408 | 429 | 500..=599);
    let mut message = format!("HTTP {status}");
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) {
        let error = &value["error"];
        if let Some(text) = error["status"]
            .as_str()
            .filter(|text| known_rpc_status(text))
        {
            message = format!("{message} status={text}");
        }
        if let Some(text) = error["code"]
            .as_str()
            .filter(|text| known_interaction_error_code(text))
        {
            message = format!("{message} code={text}");
        }
    }
    crate::SpeechError::backend(backend, retryable, message)
}

// A malformed successful HTTP response may also reflect credentials in
// its top-level interaction status. Only describe known unfinished states.
fn interaction_status_message(status: &str) -> &'static str {
    match status {
        "in_progress" => "the response status is in_progress",
        "requires_action" => "the response status is requires_action",
        "cancelled" => "the response status is cancelled",
        "incomplete" => "the response status is incomplete",
        "requires_continuation" => "the response status is requires_continuation",
        _ => "the response has an unknown status",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detail(error: &crate::SpeechError) -> String {
        match std::error::Error::source(error) {
            Some(source) => format!("{error}: {source}"),
            None => error.to_string(),
        }
    }

    #[test]
    fn only_consumed_output_is_validated() {
        use serde_json::{Value, json};
        let baseline = json!({"status":"completed","steps":[{"type":"model_output","content":[
            {"type":"text","text":"words"},{"type":"audio","data":"AQI="}
        ]}]});
        for kind in [
            Some("model_output"),
            Some("user_input"),
            Some("tool_output"),
            Some("system_input"),
            None,
        ] {
            for wrong in [
                Value::Null,
                json!(false),
                json!(7),
                json!([]),
                json!({}),
                json!(""),
                json!({"unexpected":1}),
            ] {
                for (field, block_kind) in [
                    ("text", "text"),
                    ("data", "audio"),
                    ("annotations", "text"),
                    ("processing", "audio"),
                ] {
                    let mut block = if block_kind == "text" {
                        json!({"type":"text","text":"extra"})
                    } else {
                        json!({"type":"audio","data":"AQI="})
                    };
                    block[field] = wrong.clone();
                    let mut value = baseline.clone();
                    let mut step = json!({"content":[block]});
                    if let Some(kind) = kind {
                        step["type"] = json!(kind);
                    }
                    value["steps"].as_array_mut().unwrap().push(step);
                    let body = serde_json::to_vec(&value).unwrap();
                    let asr_ok =
                        kind != Some("model_output") || field != "text" || wrong.is_string();
                    let tts_ok = kind != Some("model_output")
                        || field != "data"
                        || wrong.as_str() == Some("");
                    assert_eq!(
                        batch::protocol::parse_text(&body).is_ok(),
                        asr_ok,
                        "ASR {value}"
                    );
                    assert_eq!(
                        tts::protocol::parse_audio(&body, 24_000).is_ok(),
                        tts_ok,
                        "TTS {value}"
                    );
                }
            }
        }
    }

    #[test]
    fn envelope_validation_ignores_unrelated_steps_but_checks_model_content() {
        use serde_json::{Value, json};
        let baseline = json!({"status":"completed","steps":[{"type":"model_output","content":[
            {"type":"text","text":"words"},{"type":"audio","data":"AQI="}
        ]}]});
        for ignored in [
            Value::Null,
            json!(false),
            json!({"type":"user_input"}),
            json!({"type":"tool_output","content":null}),
            json!({"type":"system_input","content":[null]}),
            json!({"content":[{"type":"text","text":"legacy"}]}),
        ] {
            let mut value = baseline.clone();
            value["steps"].as_array_mut().unwrap().push(ignored);
            let body = serde_json::to_vec(&value).unwrap();
            assert_eq!(batch::protocol::parse_text(&body).unwrap(), "words");
            assert_eq!(tts::protocol::parse_audio(&body, 24_000).unwrap(), [1, 2]);
        }
        for wrong in [Value::Null, json!(false), json!(7), json!({}), json!("")] {
            for path in ["/status", "/steps", "/steps/0/content"] {
                let mut value = baseline.clone();
                *value.pointer_mut(path).unwrap() = wrong.clone();
                let body = serde_json::to_vec(&value).unwrap();
                assert!(batch::protocol::parse_text(&body).is_err(), "{value}");
                assert!(
                    tts::protocol::parse_audio(&body, 24_000).is_err(),
                    "{value}"
                );
            }
        }
        let wordless = br#"{"status":"completed","steps":[{"type":"model_output"}]}"#;
        assert_eq!(batch::protocol::parse_text(wordless).unwrap(), "");
        assert!(tts::protocol::parse_audio(wordless, 24_000).is_err());
    }

    #[test]
    fn api_key_header_is_sensitive_and_invalid_value_is_not_echoed() {
        let key = crate::Secret::new("AIza-synthetic-test");
        let headers = api_key_headers(&key).unwrap();
        let value = &headers["x-goog-api-key"];
        assert!(value.is_sensitive());
        assert_eq!(value.to_str().unwrap(), key.expose());
        assert!(!format!("{headers:?}").contains(key.expose()));
        let invalid = crate::Secret::new("AIza-synthetic-test\n");
        let error = api_key_headers(&invalid).unwrap_err();
        assert!(matches!(error, crate::SpeechError::InvalidInput(_)));
        assert!(!detail(&error).contains("AIza-synthetic-test"));
    }

    #[test]
    fn arbitrary_error_fields_are_not_echoed() {
        let error = parse_error(
            "gemini-transcribe",
            401,
            br#"{"error":{"code":"AIza-synthetic-test","status":"AIza-synthetic-test","type":"AIza-synthetic-test","message":"AIza-synthetic-test"}}"#,
        );
        assert_eq!(
            detail(&error),
            "backend `gemini-transcribe` failed: HTTP 401"
        );
        let error = parse_error(
            "gemini-transcribe",
            429,
            br#"{"error":{"status":"RESOURCE-EXHAUSTED!","code":"too_many_requests!"}}"#,
        );
        assert_eq!(
            detail(&error),
            "backend `gemini-transcribe` failed: HTTP 429"
        );
        assert!(error.retryable());
        assert_eq!(
            interaction_status_message("incomplete"),
            "the response status is incomplete"
        );
        assert_eq!(
            interaction_status_message("AIza-synthetic-test"),
            "the response has an unknown status"
        );
    }

    #[test]
    fn error_shapes_keep_codes_but_never_the_message() {
        // generateContent-style: numeric code, status string.
        let numeric = parse_error(
            "gemini-transcribe",
            429,
            br#"{"error":{"code":429,"message":"AIza-secret quota","status":"RESOURCE_EXHAUSTED"}}"#,
        );
        assert!(numeric.retryable());
        assert_eq!(
            detail(&numeric),
            "backend `gemini-transcribe` failed: HTTP 429 status=RESOURCE_EXHAUSTED"
        );
        // Interactions-style: string code, no status.
        let stringy = parse_error(
            "gemini-speech",
            429,
            br#"{"error":{"code":"too_many_requests","message":"AIza-secret slow down"}}"#,
        );
        assert!(stringy.retryable());
        let text = detail(&stringy);
        assert!(text.contains("code=too_many_requests"), "{text}");
        assert!(!text.contains("AIza-secret"), "{text}");
        let bad = parse_error(
            "gemini-speech",
            400,
            br#"{"error":{"code":"invalid_request"}}"#,
        );
        assert!(!bad.retryable());
        assert!(detail(&bad).contains("code=invalid_request"));
    }
}
