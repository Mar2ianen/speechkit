//! Batch transcription through the Interactions API, split into pure
//! protocol functions and the HTTP transport.

mod client;
pub(crate) mod protocol;

pub use client::{GeminiTranscribe, GeminiTranscribeConfig};
