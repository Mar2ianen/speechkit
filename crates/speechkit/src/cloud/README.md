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

`GeminiLiveTranscribe` reads its connection the same way. It receives interim hypotheses as partial results and a finalized transcript per segment, reports speech activity from the service's voice activity with audio offsets (assuming the stated maximum lag), and sends no word timestamps, so a segment ends at the audio sent when its final arrived. Feed it at realtime pace, as a microphone does: the service paces its processing by arrival, and flooded audio can lag or never finalize. The service keeps a connection for ten minutes; a stream reconnects when warned or near the limit, winding the old connection down first so its last segment is finalized by the service before it closes. Interim text is never promoted to a segment client-side; speech the service ended without a final transcript closes empty, and speech it never finalizes within the timeout fails the session retryably.

`GeminiTranscribe` uploads a session (or, behind a `VadBackend`, one utterance) as inline WAV in a single Interactions request, verbatim by default; its hints go out as the custom vocabulary. Both Interactions backends send `store: false`, so no file and no interaction object is retained on the service; word annotations a response carries are not exposed as timestamps or speakers. `GeminiSpeech` makes one unary Interactions request per text chunk for raw PCM, so it does not stream audio, and the service has no speed control.

OpenAI keeps a Realtime session for at most 60 minutes, so an `OpenAiRealtime` stream reconnects on its own: at the first pause after about 55 minutes, or anyway at 59. The old connection finishes its transcripts first, and times and utterance IDs go on across connections, so the session never notices; without a pause, the utterance in progress becomes two segments.
