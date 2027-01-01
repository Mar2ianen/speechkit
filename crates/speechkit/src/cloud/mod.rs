#![doc = include_str!("README.md")]

#[cfg(any(feature = "openai", feature = "gemini"))]
pub(crate) mod http;
#[cfg(any(feature = "websocket", feature = "gemini"))]
mod runtime;
#[cfg(any(feature = "websocket", feature = "gemini"))]
pub use runtime::CloudRuntime;

#[cfg(feature = "dashscope")]
mod dashscope;
#[cfg(feature = "dashscope")]
pub use dashscope::{DashScopeAsr, DashScopeAsrConfig, DashScopeTts, DashScopeTtsConfig};
#[cfg(feature = "gemini")]
mod gemini;
#[cfg(feature = "gemini")]
pub use gemini::{GeminiSpeech, GeminiSpeechConfig, GeminiTranscribe, GeminiTranscribeConfig};
#[cfg(feature = "openai")]
mod openai;
#[cfg(feature = "openai")]
pub use openai::{
    OpenAiRealtime, OpenAiRealtimeConfig, OpenAiSpeech, OpenAiSpeechConfig, OpenAiTranscription,
    OpenAiTranscriptionConfig,
};
// The internal `websocket` feature alone builds only the runtime.
#[cfg(any(feature = "openai", feature = "dashscope", feature = "gemini"))]
mod pcm;
#[cfg(any(feature = "openai", feature = "dashscope"))]
mod ws;
