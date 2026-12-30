//! Google Gemini speech services.

pub(crate) mod batch;
pub(crate) mod live;
pub(crate) mod tts;

pub use batch::{GeminiTranscribe, GeminiTranscribeConfig};
pub use live::{GeminiLiveTranscribe, GeminiLiveTranscribeConfig};
pub use tts::{GeminiSpeech, GeminiSpeechConfig};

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
