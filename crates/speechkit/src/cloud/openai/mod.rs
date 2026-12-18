//! OpenAI and OpenAI-compatible services.

pub(crate) mod http;
pub(crate) mod realtime;
pub(crate) mod speech;

pub use http::{OpenAiTranscription, OpenAiTranscriptionConfig};
pub use realtime::{OpenAiRealtime, OpenAiRealtimeConfig};
pub use speech::{OpenAiSpeech, OpenAiSpeechConfig};

/// The OpenAI API root, the default endpoint of the HTTP backends.
const OPENAI_API: &str = "https://api.openai.com/v1";

/// Maps a reqwest failure for `backend`. Network trouble is retryable.
pub(crate) use crate::cloud::http::transport;
