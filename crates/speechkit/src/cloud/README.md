Cloud speech backends: OpenAI-compatible transcription, OpenAI Realtime and speech, DashScope recognition and synthesis, and Gemini transcription and speech.

| Feature | Contents |
|---|---|
| `openai` | `OpenAiTranscription`: any server implementing `POST /v1/audio/transcriptions`; `OpenAiRealtime`: streaming recognition over the Realtime WebSocket API; `OpenAiSpeech`: synthesis with `POST /v1/audio/speech` |
| `dashscope` | `DashScopeAsr`: Paraformer real-time recognition; `DashScopeTts`: streaming synthesis |
| `gemini` | `GeminiTranscribe`: batch transcription through the Interactions API; `GeminiLiveTranscribe`: streaming transcription over the Live API WebSocket; `GeminiSpeech`: synthesis through the Interactions API |

Each backend is configured by the `…Config` of the same name.

No feature is on by default.

Every backend takes a [`CloudRuntime`]: either a handle to your own Tokio runtime, or a runtime you create explicitly with `CloudRuntime::owned`. speechkit never starts a runtime you cannot see.

speechkit never retries. A failed request reports `SpeechError::retryable()`: true for timeouts, connection failures, and HTTP 408, 429, and 5xx.

The streaming recognizers, `OpenAiRealtime` and `DashScopeAsr`, read their connection in a task on that runtime, so results reach the session as they arrive, even while no audio is pushed, and a dropped connection fails the session at once. They report speech activity from the service: server VAD for Realtime (or a VAD of your own with `OpenAiRealtimeConfig::with_vad`), and sentence boundaries for DashScope. A service reports nothing while the user is silent, so each assumes a stated maximum lag, `with_activity_lag` (1 s by default); a service slower than that can end a turn or a session early.

`GeminiLiveTranscribe` reads its connection the same way, but the Live transcription service reports no speech activity and no word timestamps: interim hypotheses arrive as partial results, each finalized transcript becomes a segment timed by the audio sent when it arrived, and the activity options (`turn_end`, `end_after_silence`, `no_speech_timeout`) are unsupported. The service keeps a connection for ten minutes; a stream reconnects when warned, splitting the speech in flight at its latest interim text.

`GeminiTranscribe` uploads a session (or, behind a `VadBackend`, one utterance) as inline WAV in a single Interactions request, verbatim by default; its hints go out as the custom vocabulary, and no file is left on the service. `GeminiSpeech` makes one unary Interactions request per text chunk for raw PCM, so it does not stream audio, and the service has no speed control.

OpenAI keeps a Realtime session for at most 60 minutes, so an `OpenAiRealtime` stream reconnects on its own: at the first pause after about 55 minutes, or anyway at 59. The old connection finishes its transcripts first, and times and utterance IDs go on across connections, so the session never notices; without a pause, the utterance in progress becomes two segments.
