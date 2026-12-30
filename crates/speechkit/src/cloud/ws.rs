//! The WebSocket transport shared by Realtime and DashScope: TLS, the
//! handshake, bounded messages, and error mapping. Protocol state lives in
//! each backend.

use std::{
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use crate::{Secret, SpeechError, speech::deadline::instant_after};
use futures::{SinkExt, StreamExt};
use serde_json::Value;
use tokio_tungstenite::{
    Connector, MaybeTlsStream, WebSocketStream,
    tungstenite::{
        Error as WsError, Message,
        client::IntoClientRequest,
        error::ProtocolError,
        http::Uri,
        protocol::{CloseFrame, WebSocketConfig, frame::coding::CloseCode},
    },
};

use crate::cloud::CloudRuntime;

type Socket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

/// The largest message accepted: 1 MiB.
const MAX_MESSAGE: usize = 1024 * 1024;

fn tls() -> Result<Arc<rustls::ClientConfig>, SpeechError> {
    static CONFIG: OnceLock<Result<Arc<rustls::ClientConfig>, String>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let roots =
                rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            rustls::ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .map(|builder| Arc::new(builder.with_root_certificates(roots).with_no_client_auth()))
            .map_err(|e| e.to_string())
        })
        .clone()
        .map_err(|e| SpeechError::backend("websocket", false, e))
}

/// Checks the settings every WebSocket backend shares: a `ws://` or
/// `wss://` endpoint, a model and key, and a positive timeout.
pub(crate) fn check_session(
    endpoint: &str,
    model: &str,
    api_key: &Secret,
    timeout: Duration,
) -> Result<(), SpeechError> {
    check_endpoint(endpoint)?;
    if model.trim().is_empty() || api_key.expose().trim().is_empty() {
        return Err(SpeechError::InvalidInput(
            "the model and API key must not be empty".into(),
        ));
    }
    if timeout.is_zero() {
        return Err(SpeechError::InvalidInput(
            "the timeout must be positive".into(),
        ));
    }
    Ok(())
}

/// Checks a `ws://` or `wss://` endpoint.
fn check_endpoint(endpoint: &str) -> Result<(), SpeechError> {
    let invalid = |why: &str| {
        Err(SpeechError::InvalidInput(format!(
            "invalid WebSocket endpoint: {why}"
        )))
    };
    if endpoint.contains('#') {
        return invalid("remove the fragment");
    }
    let Ok(uri) = endpoint.parse::<Uri>() else {
        return invalid("not a URL");
    };
    let websocket = uri
        .scheme_str()
        .is_some_and(|scheme| ["ws", "wss"].iter().any(|s| scheme.eq_ignore_ascii_case(s)));
    if !websocket || uri.host().is_none_or(str::is_empty) {
        return invalid("use a ws:// or wss:// URL with a host");
    }
    if uri
        .authority()
        .is_some_and(|authority| authority.as_str().contains('@'))
    {
        return invalid("credentials belong in the API key, not the URL");
    }
    Ok(())
}

/// Maps a WebSocket failure. Network trouble is retryable.
pub(crate) fn failure(backend: &str, error: &WsError) -> SpeechError {
    let (retryable, message) = match error {
        WsError::ConnectionClosed
        | WsError::AlreadyClosed
        | WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake) => {
            (true, "the connection closed".to_owned())
        }
        WsError::Io(e) => (true, format!("I/O failed: {}", e.kind())),
        WsError::Tls(_) => (true, "the TLS handshake failed".to_owned()),
        WsError::Capacity(_) => (false, "a message exceeded the size limit".to_owned()),
        WsError::Http(response) => {
            let status = response.status().as_u16();
            (
                matches!(status, 408 | 429 | 500..=599),
                format!("the handshake returned HTTP {status}"),
            )
        }
        WsError::Url(_) | WsError::HttpFormat(_) => (false, "the request is invalid".to_owned()),
        _ => (false, "the WebSocket protocol failed".to_owned()),
    };
    SpeechError::backend(backend.to_owned(), retryable, message)
}

/// A message from the server.
#[derive(Debug)]
pub(crate) enum Incoming {
    /// A text message holding JSON.
    Json(Value),
    /// A binary message.
    Binary(
        #[cfg_attr(
            not(any(feature = "dashscope", feature = "gemini")),
            expect(
                dead_code,
                reason = "only DashScope synthesis reads binary audio, and Gemini Live reads binary JSON"
            )
        )]
        Vec<u8>,
    ),
}

/// A socket termination retains its structured close code separately from the
/// sanitized error; protocol and transport failures are not peer close frames.
pub(crate) struct SocketEnd {
    error: SpeechError,
    pub(crate) close_code: Option<u16>,
}

impl SocketEnd {
    /// Code 1008 can denote a timeout after a session is established,
    /// but before setup it can be a permanent authentication or policy
    /// rejection. This only changes reporting, never accepts the close or
    /// retries the operation. Explicit structured errors remain unchanged.
    fn into_error(self, setup_complete: bool) -> SpeechError {
        let mut error = self.error;
        if setup_complete
            && self.close_code == Some(1008)
            && let SpeechError::Backend { retryable, .. } = &mut error
        {
            *retryable = true;
        }
        error
    }
}

impl From<SpeechError> for SocketEnd {
    fn from(error: SpeechError) -> Self {
        Self {
            error,
            close_code: None,
        }
    }
}

/// Decodes what the socket yielded: `Ok(None)` for a control frame, which
/// tungstenite answers itself, and an error once the connection ends.
fn decode(
    backend: &'static str,
    message: Option<Result<Message, WsError>>,
) -> Result<Option<Incoming>, SocketEnd> {
    match message {
        None => Err(SpeechError::backend(backend, true, "the connection closed").into()),
        Some(Err(error)) => Err(failure(backend, &error).into()),
        Some(Ok(Message::Text(text))) => serde_json::from_str(&text)
            .map(|value| Some(Incoming::Json(value)))
            .map_err(|_| {
                SpeechError::backend(backend, false, "a message is not valid JSON").into()
            }),
        Some(Ok(Message::Binary(bytes))) => Ok(Some(Incoming::Binary(bytes.to_vec()))),
        Some(Ok(Message::Close(frame))) => {
            // Never reflect peer-provided close reason text.
            let code = frame.map(|frame| u16::from(frame.code));
            let retryable = !matches!(code, Some(1002 | 1003 | 1007 | 1008 | 1009 | 1010));
            let message = code.map_or_else(
                || "the server closed the connection".to_owned(),
                |code| format!("the server closed the connection (code {code})"),
            );
            Err(SocketEnd {
                error: SpeechError::backend(backend, retryable, message),
                close_code: code,
            })
        }
        Some(Ok(_)) => Ok(None),
    }
}

/// Sends `message` on `sink`, giving up after `timeout`.
async fn send_within<S>(
    backend: &'static str,
    sink: &mut S,
    message: Message,
    timeout: Duration,
) -> Result<(), SpeechError>
where
    S: futures::Sink<Message, Error = WsError> + Unpin,
{
    match tokio::time::timeout(timeout, sink.send(message)).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(failure(backend, &error)),
        Err(_) => Err(SpeechError::backend(backend, true, "sending timed out")),
    }
}

/// The close frame sent when a connection ends normally.
fn close_frame() -> Message {
    Message::Close(Some(CloseFrame {
        code: CloseCode::Normal,
        reason: "finished".into(),
    }))
}

/// A connected WebSocket used from a blocking thread. Dropping it without
/// [`close`](Self::close) ends the TCP connection without a close handshake.
pub(crate) struct Ws {
    runtime: CloudRuntime,
    socket: Option<Socket>,
    backend: &'static str,
    /// At least one task was acknowledged on this socket.
    setup_complete: bool,
}

#[cfg_attr(
    not(feature = "dashscope"),
    expect(
        dead_code,
        reason = "only DashScope synthesis reads the socket from its own thread"
    )
)]
impl Ws {
    /// Connects, sending `key` as a bearer token plus `headers`.
    pub(crate) fn connect(
        runtime: CloudRuntime,
        backend: &'static str,
        endpoint: &str,
        key: &Secret,
        headers: &[(&'static str, &'static str)],
        timeout: Duration,
    ) -> Result<Self, SpeechError> {
        Self::connect_with_auth(
            runtime,
            backend,
            endpoint,
            Some(("Authorization", format!("Bearer {}", key.expose()))),
            headers,
            timeout,
        )
    }

    /// Connects to `endpoint`, sending `auth` as a header plus `headers`.
    /// The authentication header is marked sensitive before transmission.
    pub(crate) fn connect_with_auth(
        runtime: CloudRuntime,
        backend: &'static str,
        endpoint: &str,
        auth: Option<(&'static str, String)>,
        headers: &[(&'static str, &'static str)],
        timeout: Duration,
    ) -> Result<Self, SpeechError> {
        let mut request = endpoint
            .into_client_request()
            .map_err(|_| SpeechError::InvalidInput("invalid WebSocket endpoint".into()))?;
        if let Some((name, value)) = auth {
            let mut value: tokio_tungstenite::tungstenite::http::HeaderValue =
                value.parse().map_err(|_| {
                    SpeechError::InvalidInput("the API key is not a valid header value".into())
                })?;
            // Kept out of the request's `Debug` output.
            value.set_sensitive(true);
            request.headers_mut().insert(name, value);
        }
        for (name, value) in headers {
            let value = value
                .parse()
                .map_err(|_| SpeechError::InvalidInput(format!("invalid header {name}")))?;
            request.headers_mut().insert(*name, value);
        }
        let mut config = WebSocketConfig::default();
        config.max_message_size = Some(MAX_MESSAGE);
        config.max_frame_size = Some(MAX_MESSAGE);
        let connector = Connector::Rustls(tls()?);
        let socket = runtime.block_on(async {
            let connecting = tokio_tungstenite::connect_async_tls_with_config(
                request,
                Some(config),
                false,
                Some(connector),
            );
            match tokio::time::timeout(timeout, connecting).await {
                Ok(Ok((socket, _))) => Ok(socket),
                Ok(Err(error)) => Err(failure(backend, &error)),
                Err(_) => Err(SpeechError::backend(
                    backend,
                    true,
                    "the connection timed out",
                )),
            }
        })?;
        Ok(Self {
            runtime,
            socket: Some(socket),
            backend,
            setup_complete: false,
        })
    }

    fn socket(&mut self) -> Result<&mut Socket, SpeechError> {
        let backend = self.backend;
        self.socket
            .as_mut()
            .ok_or_else(|| SpeechError::backend(backend, true, "the connection is closed"))
    }

    /// Sends a message.
    pub(crate) fn send(&mut self, message: Message, timeout: Duration) -> Result<(), SpeechError> {
        let backend = self.backend;
        let runtime = self.runtime.clone();
        let socket = self.socket()?;
        runtime.block_on(send_within(backend, socket, message, timeout))
    }

    /// Sends a JSON text message.
    pub(crate) fn send_json(
        &mut self,
        value: &Value,
        timeout: Duration,
    ) -> Result<(), SpeechError> {
        self.send(Message::Text(value.to_string().into()), timeout)
    }

    /// The time left before `deadline`, or a retryable error once it has
    /// passed.
    pub(crate) fn time_left(&self, deadline: Instant) -> Result<Duration, SpeechError> {
        deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| {
                SpeechError::backend(self.backend, true, "the server did not answer in time")
            })
    }

    /// Waits up to `timeout` for a JSON or binary message. `Ok(None)`
    /// means nothing arrived in time, or a control frame arrived.
    pub(crate) fn recv_frame(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<Incoming>, SpeechError> {
        let backend = self.backend;
        let runtime = self.runtime.clone();
        let socket = self.socket()?;
        let waited = runtime.block_on(async { tokio::time::timeout(timeout, socket.next()).await });
        let Ok(message) = waited else {
            // Nothing arrived in time.
            return Ok(None);
        };
        if matches!(message, Some(Ok(Message::Close(_)))) {
            self.socket = None;
        }
        decode(backend, message).map_err(|end| end.into_error(self.setup_complete))
    }

    /// Records that a task was acknowledged on the current connection.
    /// The socket can be reused by subsequent tasks.
    pub(crate) fn acknowledge_setup(&mut self) {
        self.setup_complete = true;
    }

    /// Closes the connection politely, ignoring failures.
    pub(crate) fn close(&mut self, timeout: Duration) {
        let Some(mut socket) = self.socket.take() else {
            return;
        };
        let _ = self
            .runtime
            .block_on(async { tokio::time::timeout(timeout, socket.send(close_frame())).await });
    }
}

/// What a [`Pushed`] connection's reader task does with each message.
pub(crate) trait Handler: Send + 'static {
    /// Handles one message as it arrives. An error ends the connection.
    fn on_message(&mut self, message: Incoming) -> Result<(), SpeechError>;

    /// Whether the connection may end now without it being an error.
    fn may_close(&self) -> bool;

    /// Whether the service has acknowledged setup on this connection.
    /// Transport upgrade alone is not setup acknowledgement.
    fn setup_complete(&self) -> bool {
        false
    }

    /// Whether this particular socket termination is an expected close.
    fn accepts_end(&self, _end: &SocketEnd) -> bool {
        self.may_close()
    }

    /// The connection ended with `error`, between calls or in one.
    fn failed(&mut self, error: &SpeechError);
}

/// The handler and how the reader task ended, shared with the stream.
struct Reading<H> {
    handler: H,
    error: Option<SpeechError>,
    ended: bool,
    /// The connection was dropped: no message reaches the handler any more.
    dropped: bool,
}

struct Reader<H> {
    state: std::sync::Mutex<Reading<H>>,
    changed: std::sync::Condvar,
}

impl<H> Reader<H> {
    fn lock(&self) -> std::sync::MutexGuard<'_, Reading<H>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Records that the connection ended with `error`.
    fn end(&self, error: SpeechError)
    where
        H: Handler,
    {
        let mut state = self.lock();
        if state.dropped {
            return;
        }
        state.handler.failed(&error);
        state.error = Some(error);
        state.ended = true;
        drop(state);
        self.changed.notify_all();
    }
}

impl<H: Handler> Reader<H> {
    /// Hands one message, or the error that ended the connection, to the
    /// handler. Returns whether the connection has ended.
    fn handle(&self, message: Result<Incoming, SocketEnd>) -> bool {
        let mut state = self.lock();
        if state.dropped {
            return true;
        }
        // The connection is gone after an error from it.
        let gone = message.is_err();
        let outcome = match message {
            Ok(message) => state.handler.on_message(message),
            Err(end) if state.handler.accepts_end(&end) => Ok(()),
            Err(end) => Err(end.into_error(state.handler.setup_complete())),
        };
        let failed = outcome.is_err();
        if let Err(error) = outcome {
            state.handler.failed(&error);
            state.error = Some(error);
        }
        state.ended = gone || failed;
        drop(state);
        self.changed.notify_all();
        gone || failed
    }
}

/// A connection whose messages a task on the runtime hands to a
/// [`Handler`] as they arrive, so events reach the session while no audio
/// is pushed (A-10). The handler runs on the runtime's blocking threads,
/// since sending a segment may run a post-processor's model. The stream
/// sends from its own thread. Dropping it stops the task, waits for a
/// message in the handler, and closes the socket before returning, since
/// the session's slot is held until then. The close waits at most
/// [`CLOSE_WAIT`], so a peer that stopped reading cannot hold the slot.
pub(crate) struct Pushed<H> {
    runtime: CloudRuntime,
    backend: &'static str,
    sink: Option<futures::stream::SplitSink<Socket, Message>>,
    reader: Arc<Reader<H>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

/// How long dropping a connection waits to close it politely.
const CLOSE_WAIT: Duration = Duration::from_secs(1);

impl Ws {
    /// Hands every message from now on to `handler`, on a task of the
    /// runtime.
    pub(crate) fn push<H: Handler>(mut self, handler: H) -> Result<Pushed<H>, SpeechError> {
        let backend = self.backend;
        let socket = self
            .socket
            .take()
            .ok_or_else(|| SpeechError::backend(backend, true, "the connection is closed"))?;
        let (sink, mut incoming) = socket.split();
        let reader = Arc::new(Reader {
            state: std::sync::Mutex::new(Reading {
                handler,
                error: None,
                ended: false,
                dropped: false,
            }),
            changed: std::sync::Condvar::new(),
        });
        let task = self.runtime.handle().spawn({
            let reader = reader.clone();
            async move {
                loop {
                    let message = match decode(backend, incoming.next().await) {
                        Ok(Some(message)) => Ok(message),
                        Ok(None) => continue,
                        Err(error) => Err(error),
                    };
                    // Awaited before the next message, so they stay in order.
                    let handling = reader.clone();
                    let ended = tokio::task::spawn_blocking(move || handling.handle(message))
                        .await
                        .unwrap_or_else(|join| {
                            reader.end(SpeechError::backend(
                                backend,
                                false,
                                format!("handling a message failed: {join}"),
                            ));
                            true
                        });
                    if ended {
                        return;
                    }
                }
            }
        });
        Ok(Pushed {
            runtime: self.runtime.clone(),
            backend,
            sink: Some(sink),
            reader,
            task: Some(task),
        })
    }
}

impl<H: Handler> Pushed<H> {
    /// Sends a message.
    pub(crate) fn send(&mut self, message: Message, timeout: Duration) -> Result<(), SpeechError> {
        let backend = self.backend;
        let Some(sink) = self.sink.as_mut() else {
            return Err(SpeechError::backend(
                backend,
                true,
                "the connection is closed",
            ));
        };
        self.runtime
            .block_on(send_within(backend, sink, message, timeout))
    }

    /// Sends a JSON text message.
    pub(crate) fn send_json(
        &mut self,
        value: &Value,
        timeout: Duration,
    ) -> Result<(), SpeechError> {
        self.send(Message::Text(value.to_string().into()), timeout)
    }

    /// Runs `f` on the handler, while no message is handled.
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut H) -> R) -> R {
        f(&mut self.reader.lock().handler)
    }

    /// The error that ended the connection, if one did.
    pub(crate) fn check(&self) -> Result<(), SpeechError> {
        match &self.reader.lock().error {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    /// Runs a state update atomically with the reader's termination status.
    #[cfg(feature = "gemini")]
    pub(crate) fn update<R>(&self, f: impl FnOnce(&mut H, bool) -> R) -> Result<R, SpeechError> {
        let mut state = self.reader.lock();
        if let Some(error) = &state.error {
            return Err(error.clone());
        }
        let ended = state.ended;
        Ok(f(&mut state.handler, ended))
    }

    /// Verify the final state and irrevocably seal this reader in the same lock.
    #[cfg(feature = "gemini")]
    pub(crate) fn seal_if(&self, ready: impl FnOnce(&mut H) -> bool) -> Result<bool, SpeechError> {
        let mut state = self.reader.lock();
        if let Some(error) = &state.error {
            return Err(error.clone());
        }
        if !ready(&mut state.handler) {
            return Ok(false);
        }
        state.dropped = true;
        Ok(true)
    }

    /// Send audio, then record its successful submission before any response
    /// can run in the handler. This never accounts a failed send.
    #[cfg(feature = "gemini")]
    pub(crate) fn send_json_then(
        &mut self,
        value: &Value,
        timeout: Duration,
        sent: impl FnOnce(&mut H),
    ) -> Result<(), SpeechError> {
        let reader = self.reader.clone();
        let mut state = reader.lock();
        if let Some(error) = &state.error {
            return Err(error.clone());
        }
        if state.ended || state.dropped {
            return Err(SpeechError::backend(
                self.backend,
                true,
                "the connection is closed",
            ));
        }
        self.send_json(value, timeout)?;
        sent(&mut state.handler);
        Ok(())
    }

    /// Stop the sealed old reader before constructing a continuation.
    #[cfg(feature = "gemini")]
    pub(crate) fn stop_reader(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
            let _ = self.runtime.block_on(task);
        }
        self.reader.lock().dropped = true;
    }

    /// The peer ended this connection without a recorded failure.
    #[cfg(feature = "gemini")]
    pub(crate) fn ended_cleanly(&self) -> bool {
        let state = self.reader.lock();
        state.ended && state.error.is_none()
    }

    /// Waits up to `timeout` until `done` holds for the handler.
    pub(crate) fn wait(
        &self,
        timeout: Duration,
        done: impl Fn(&H) -> bool,
    ) -> Result<(), SpeechError> {
        let deadline = instant_after(Instant::now(), timeout);
        let mut state = self.reader.lock();
        loop {
            if done(&state.handler) {
                return Ok(());
            }
            if let Some(error) = &state.error {
                return Err(error.clone());
            }
            if state.ended {
                return Err(SpeechError::backend(
                    self.backend,
                    true,
                    "the connection closed",
                ));
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return Err(SpeechError::backend(
                    self.backend,
                    true,
                    "the server did not answer in time",
                ));
            };
            state = self
                .reader
                .changed
                .wait_timeout(state, left)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
    }

    /// Closes the connection politely, ignoring failures.
    pub(crate) fn close(&mut self, timeout: Duration) {
        let Some(mut sink) = self.sink.take() else {
            return;
        };
        let _ = self
            .runtime
            .block_on(async { tokio::time::timeout(timeout, sink.send(close_frame())).await });
    }
}

impl<H> Drop for Pushed<H> {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
            let _ = self.runtime.block_on(task);
        }
        // The aborted task may have left a message with the handler: wait
        // for it, and keep any later one from reaching the handler.
        self.reader.lock().dropped = true;
        if let Some(mut sink) = self.sink.take() {
            // Closing flushes what is buffered, which never ends on a peer
            // that stopped reading, so the whole close is bounded.
            let closing = async {
                let _ = sink.send(close_frame()).await;
                sink.close().await
            };
            let _ = self
                .runtime
                .block_on(async { tokio::time::timeout(CLOSE_WAIT, closing).await });
        }
    }
}

/// The text of a server error field, trimmed and capped at 300 characters.
#[cfg(any(feature = "openai", feature = "dashscope", test))]
pub(crate) fn field(value: &Value) -> Option<String> {
    let text = value.as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    let mut out: String = text.chars().take(300).collect();
    if out.len() < text.len() {
        out.push('…');
    }
    Some(out)
}

/// `"{prefix} ({code}: {message})"`, degrading gracefully.
#[cfg(any(feature = "openai", feature = "dashscope", test))]
pub(crate) fn server_error(
    backend: &str,
    prefix: &str,
    code: &Value,
    message: &Value,
    retryable: bool,
) -> SpeechError {
    let detail = match (field(code), field(message)) {
        (Some(code), Some(message)) => format!("{prefix} ({code}: {message})"),
        (None, Some(message)) => format!("{prefix} ({message})"),
        (Some(code), None) => format!("{prefix} ({code})"),
        (None, None) => prefix.to_owned(),
    };
    SpeechError::backend(backend.to_owned(), retryable, detail)
}

#[cfg(feature = "dashscope")]
pub(crate) use tokio_tungstenite::tungstenite::Message as WsMessage;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints() {
        for good in [
            "wss://api.openai.com/v1/realtime?intent=transcription",
            "ws://127.0.0.1:9000/x",
            "ws://[::1]:9000/x",
            "WSS://example.com/x",
        ] {
            assert!(check_endpoint(good).is_ok(), "{good}");
        }
        for bad in [
            "https://x",
            "wss://",
            "wss://user:pw@x/",
            "wss://x/#f",
            "wss://x@/",
            "wss://a b/",
            "nothing",
        ] {
            assert!(check_endpoint(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn server_errors() {
        let long = "m".repeat(400);
        let error = server_error(
            "b",
            "failed",
            &Value::from("quota"),
            &Value::from(long.as_str()),
            true,
        );
        let text = std::error::Error::source(&error).unwrap().to_string();
        assert!(text.starts_with("failed (quota: mmm"), "{text}");
        assert!(text.ends_with("…)"), "{text}");
        assert!(error.retryable());
        let bare = server_error("b", "failed", &Value::Null, &Value::from(" "), false);
        assert_eq!(
            std::error::Error::source(&bare).unwrap().to_string(),
            "failed"
        );
        let code_only = server_error("b", "failed", &Value::from("x"), &Value::Null, false);
        assert_eq!(
            std::error::Error::source(&code_only).unwrap().to_string(),
            "failed (x)"
        );
    }

    struct Ignore;

    impl Handler for Ignore {
        fn on_message(&mut self, _: Incoming) -> Result<(), SpeechError> {
            Ok(())
        }

        fn may_close(&self) -> bool {
            true
        }

        fn failed(&mut self, _: &SpeechError) {}
    }

    #[cfg(feature = "gemini")]
    #[test]
    fn sealed_reader_cannot_dispatch_late_events() {
        struct Count(usize);
        impl Handler for Count {
            fn on_message(&mut self, _: Incoming) -> Result<(), SpeechError> {
                self.0 += 1;
                Ok(())
            }
            fn may_close(&self) -> bool {
                false
            }
            fn failed(&mut self, _: &SpeechError) {
                self.0 += 1;
            }
        }
        let reader = Arc::new(Reader {
            state: std::sync::Mutex::new(Reading {
                handler: Count(0),
                error: None,
                ended: false,
                dropped: false,
            }),
            changed: std::sync::Condvar::new(),
        });
        let pushed = Pushed {
            runtime: CloudRuntime::owned(1).unwrap(),
            backend: "test",
            sink: None,
            reader: reader.clone(),
            task: None,
        };
        assert!(pushed.seal_if(|_| true).unwrap());
        assert!(reader.handle(Ok(Incoming::Json(Value::Null))));
        reader.end(SpeechError::backend("test", true, "late error"));
        assert_eq!(pushed.with(|h| h.0), 0);
        assert!(pushed.check().is_ok());
    }

    /// Dropping a connection whose peer stopped reading returns after
    /// about `CLOSE_WAIT`, instead of waiting for the peer forever: the
    /// session's slot is held until it returns.
    #[test]
    fn dropping_a_stalled_connection_is_bounded() {
        let runtime = CloudRuntime::owned(2).unwrap();
        let (address_tx, address_rx) = std::sync::mpsc::channel();
        // Accepts one connection, then holds it without reading.
        runtime.handle().spawn(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            address_tx.send(listener.local_addr().unwrap()).unwrap();
            let (stream, _) = listener.accept().await.unwrap();
            let _ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            std::future::pending::<()>().await;
        });
        let address = address_rx.recv().unwrap();
        let ws = Ws::connect(
            runtime.clone(),
            "test",
            &format!("ws://{address}/"),
            &Secret::new("key"),
            &[],
            Duration::from_secs(5),
        )
        .unwrap();
        let mut pushed = ws.push(Ignore).unwrap();
        // Send until the socket's buffers are full and a send times out.
        let chunk = vec![0_u8; 256 * 1024];
        let full = (0..4_000).any(|_| {
            pushed
                .send(
                    Message::Binary(chunk.clone().into()),
                    Duration::from_millis(200),
                )
                .is_err()
        });
        assert!(full, "the socket never filled");

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(pushed);
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(CLOSE_WAIT * 5).is_ok(),
            "dropping waited on a peer that stopped reading"
        );
    }

    #[test]
    fn close_retryability_respects_phase_and_exact_peer_code() {
        for setup_complete in [false, true] {
            for (code, expected) in [
                (1000, true),
                (1001, true),
                (1002, false),
                (1003, false),
                (1007, false),
                (1008, setup_complete),
                (1009, false),
                (1010, false),
                (1011, true),
            ] {
                let frame = CloseFrame {
                    code: CloseCode::from(code),
                    reason: "peer-private-marker".into(),
                };
                let end =
                    decode("b", Some(Ok(Message::Close(Some(frame))))).expect_err("peer close");
                assert_eq!(end.close_code, Some(code));
                let error = end.into_error(setup_complete);
                assert_eq!(
                    error.retryable(),
                    expected,
                    "code {code}, setup {setup_complete}"
                );
                let detail = std::error::Error::source(&error).unwrap().to_string();
                assert!(detail.contains(&format!("code {code}")));
                assert!(!format!("{error:?} {detail}").contains("peer-private-marker"));
            }

            // Structured backend failure carries no peer-close identity,
            // so an acknowledged session cannot reinterpret it.
            let error = SocketEnd::from(SpeechError::backend("b", false, "denied"))
                .into_error(setup_complete);
            assert!(!error.retryable());

            // HTTP authentication refusal remains permanent, including
            // while attempting to establish a later connection.
            for status in [401_u16, 403] {
                let response = tokio_tungstenite::tungstenite::http::Response::builder()
                    .status(status)
                    .body(None)
                    .unwrap();
                let error = SocketEnd::from(failure("b", &WsError::Http(response.into())))
                    .into_error(setup_complete);
                assert!(!error.retryable());
            }
        }
    }

    #[test]
    fn failures_map_retryability() {
        assert!(failure("b", &WsError::ConnectionClosed).retryable());
        let reset = WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake);
        assert!(failure("b", &reset).retryable());
        assert!(!failure("b", &WsError::Utf8(String::new())).retryable());
    }
}
