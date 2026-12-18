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
/// object is `{"error": {"code": 429, "message": "...", "status": "..."}}`;
/// the message is not echoed, and only a sanitized `status` is kept.
/// 408, 429, and 5xx are retryable; other statuses are not.
pub(crate) fn parse_error(backend: &str, status: u16, body: &[u8]) -> crate::SpeechError {
    let retryable = matches!(status, 408 | 429 | 500..=599);
    let mut message = format!("HTTP {status}");
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(body)
        && let Some(text) = value["error"]["status"].as_str()
    {
        let text: String = text
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            .take(64)
            .collect();
        if !text.is_empty() {
            message = format!("{message} status={text}");
        }
    }
    crate::SpeechError::backend(backend, retryable, message)
}
