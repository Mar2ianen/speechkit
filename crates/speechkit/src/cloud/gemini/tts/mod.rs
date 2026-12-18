//! `POST /v1beta/interactions` speech synthesis, split into pure
//! protocol functions and the HTTP transport.

mod client;
pub(crate) mod protocol;

pub use client::{GeminiSpeech, GeminiSpeechConfig};
