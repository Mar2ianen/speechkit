//! Live transcription over the Gemini Live API WebSocket, at 16 kHz
//! PCM, split into pure protocol functions, the session state machine,
//! and the transport.

mod client;
pub(crate) mod protocol;
pub(crate) mod state;

pub use client::{GeminiLiveTranscribe, GeminiLiveTranscribeConfig};
