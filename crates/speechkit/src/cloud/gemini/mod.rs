//! Google Gemini speech services.

pub(crate) mod batch;
pub(crate) mod live;
pub(crate) mod tts;

pub use batch::{GeminiTranscribe, GeminiTranscribeConfig};
pub use live::{GeminiLiveTranscribe, GeminiLiveTranscribeConfig};
pub use tts::{GeminiSpeech, GeminiSpeechConfig};

/// The Gemini API root, the default endpoint of the HTTP backends.
pub(crate) const GEMINI_API: &str = "https://generativelanguage.googleapis.com/v1beta";

/// The error for a non-success status, named `backend`. Google's error
/// object is `{"error": {"code": ..., "message": "...", "status": "..."}}`
/// with the code a number or a string such as `too_many_requests`
/// depending on the endpoint; the message is not echoed, and only
/// sanitized `status`, `code`, and `type` strings are kept.
/// 408, 429, and 5xx are retryable; other statuses are not.
pub(crate) fn parse_error(backend: &str, status: u16, body: &[u8]) -> crate::SpeechError {
    let retryable = matches!(status, 408 | 429 | 500..=599);
    let mut message = format!("HTTP {status}");
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) {
        for key in ["status", "code", "type"] {
            if let Some(text) = value["error"][key].as_str() {
                let text: String = text
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                    .take(64)
                    .collect();
                if !text.is_empty() {
                    message = format!("{message} {key}={text}");
                }
            }
        }
    }
    crate::SpeechError::backend(backend, retryable, message)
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
