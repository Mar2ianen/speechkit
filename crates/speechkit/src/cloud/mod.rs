#![doc = include_str!("README.md")]

#[cfg(any(feature = "openai", feature = "gemini"))]
pub(crate) mod http;
#[cfg(feature = "websocket")]
mod runtime;
#[cfg(feature = "websocket")]
pub use runtime::CloudRuntime;

#[cfg(feature = "dashscope")]
mod dashscope;
#[cfg(feature = "dashscope")]
pub use dashscope::{DashScopeAsr, DashScopeAsrConfig, DashScopeTts, DashScopeTtsConfig};
#[cfg(feature = "gemini")]
mod gemini;
#[cfg(feature = "gemini")]
pub use gemini::{
    GeminiLiveTranscribe, GeminiLiveTranscribeConfig, GeminiSpeech, GeminiSpeechConfig,
    GeminiTranscribe, GeminiTranscribeConfig,
};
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
#[cfg(any(feature = "openai", feature = "dashscope", feature = "gemini"))]
mod ws;
