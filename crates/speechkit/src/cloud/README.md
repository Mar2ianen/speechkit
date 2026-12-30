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

`GeminiLiveTranscribe` reads its connection the same way. It receives interim hypotheses as partial results and a finalized transcript per segment, reports speech activity from the service's voice activity with audio offsets (assuming the stated maximum lag), and sends no word timestamps, so a segment ends at the audio sent when its final arrived. The backend splits audio into bounded blocks and paces faster-than-realtime callers, including file input; flooded audio can otherwise lag or never finalize. The API key travels in a sensitive `x-goog-api-key` header, not a query parameter. A stream rotates connections on a service warning or near the observed ten-minute connection limit, sealing the old reader before opening its replacement; an expected idle peer close after the observed 120-second threshold is recoverable only when no speech is observed in flight. A per-segment generation completion is not an end-of-stream acknowledgement. Finishing waits for a configurable post-send quiet interval (default three seconds, in addition to the service timeout); a longer interval trades latency for a wider observation window. Interim text is never promoted to final words. Eligible ended speech can close empty at a boundary, and unresolved observed speech fails rather than being reported as successfully finalized. Unseen finals delayed beyond the quiet window cannot be ruled out by the protocol. When new speech begins before an earlier observed utterance can be settled, the backend fails retryably rather than assigning ambiguous, unlabelled transcripts to the wrong speech.

`GeminiTranscribe` uploads a session (or, behind a `VadBackend`, one utterance) as inline WAV in a single Interactions request, verbatim by default; its hints go out as the custom vocabulary. Both Interactions backends send `store: false`, so no file and no interaction object is retained on the service; word annotations a response carries are not exposed as timestamps or speakers. `GeminiSpeech` makes one unary Interactions request per text chunk for raw PCM, so it does not stream audio, and the service has no speed control.

OpenAI keeps a Realtime session for at most 60 minutes, so an `OpenAiRealtime` stream reconnects on its own: at the first pause after about 55 minutes, or anyway at 59. The old connection finishes its transcripts first, and times and utterance IDs go on across connections, so the session never notices; without a pause, the utterance in progress becomes two segments.
