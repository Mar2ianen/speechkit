//! HTTP helpers shared by the cloud backends: endpoint joining, error
//! mapping, and transport failures.

use crate::SpeechError;
use reqwest::Url;
use serde_json::Value;

/// `base_url` with `path` appended. The root must be a plain http(s) URL
/// with a host, without credentials, a query, or a fragment, and must not
/// already end in the endpoint path.
///
/// # Errors
///
/// [`SpeechError::InvalidInput`] if the root is not such a URL.
pub(crate) fn endpoint_for(base_url: &str, path: &str) -> Result<Url, SpeechError> {
    let invalid = |why: &str| SpeechError::InvalidInput(format!("invalid API base URL: {why}"));
    let mut url = Url::parse(base_url).map_err(|_| invalid("not a URL"))?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err(invalid("use an http:// or https:// URL with a host"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(invalid("credentials belong in the API key, not the URL"));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(invalid("remove the query and fragment"));
    }
    let root = url.path().trim_end_matches('/').to_owned();
    if root.ends_with(&format!("/{path}")) {
        return Err(invalid("give the API root, without the endpoint path"));
    }
    url.set_path(&format!("{root}/{path}"));
    Ok(url)
}

/// The error for a non-success status, named `backend`. The body is not
/// echoed, since a proxy might reflect request headers; only sanitized
/// error type and code fields of an OpenAI-style error object are kept.
///
/// 408, 429, and 5xx are retryable; other statuses are not.
#[cfg_attr(
    not(feature = "openai"),
    expect(dead_code, reason = "only the OpenAI backends use it")
)]
pub(crate) fn parse_error_for(backend: &str, status: u16, body: &[u8]) -> SpeechError {
    let retryable = matches!(status, 408 | 429 | 500..=599);
    let mut message = format!("HTTP {status}");
    if let Ok(value) = serde_json::from_slice::<Value>(body) {
        let error = &value["error"];
        for key in ["type", "code"] {
            if let Some(text) = error.get(key).and_then(Value::as_str) {
                let text: String = text
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                    .take(64)
                    .collect();
                message = format!("{message} {key}={text}");
            }
        }
    }
    SpeechError::backend(backend, retryable, message)
}

/// Maps a reqwest failure for `backend`. Network trouble is retryable.
pub(crate) fn transport(backend: &str, error: &reqwest::Error) -> SpeechError {
    let message = if error.is_timeout() {
        "the request timed out"
    } else if error.is_connect() {
        "could not connect"
    } else if error.is_body() || error.is_decode() {
        "the response body could not be read"
    } else if error.is_builder() {
        return SpeechError::backend(backend, false, "the request could not be built");
    } else {
        "the request failed"
    };
    SpeechError::backend(backend, true, message)
}
