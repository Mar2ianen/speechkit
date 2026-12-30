//! Showing progress on stderr while a session runs.

use std::io::Write;

use std::time::Instant;

use speechkit::{
    RecvError,
    asr::{AsrSession, AsrUpdate, AsrUpdates, UtteranceId},
};

use crate::output::short_time;

/// Prints updates on stderr: committed segments with their times, and on
/// an interactive terminal, partial results rewriting one line.
struct Display<'a> {
    stderr: &'a mut dyn Write,
    interactive: bool,
    partial_shown: Option<UtteranceId>,
}

impl Display<'_> {
    /// Shows `update`, and says whether the session closed.
    fn show(&mut self, update: &AsrUpdate) -> bool {
        let clear = if self.partial_shown.is_some() {
            "\r\x1b[K"
        } else {
            ""
        };
        let stderr = &mut *self.stderr;
        let _ = match update {
            AsrUpdate::Segment(segment) => {
                self.partial_shown = None;
                match segment.text.trim() {
                    "" => write!(stderr, "{clear}"),
                    text => writeln!(
                        stderr,
                        "{clear}[{} → {}] {text}",
                        short_time(segment.start),
                        short_time(segment.end),
                    ),
                }
            }
            AsrUpdate::Partial(partial) if self.interactive => {
                if partial.text.is_empty() {
                    // A final with no words clears only its own interim.
                    if self.partial_shown == Some(partial.utterance) {
                        self.partial_shown = None;
                        write!(stderr, "{clear}")
                    } else {
                        Ok(())
                    }
                } else {
                    self.partial_shown = Some(partial.utterance);
                    write!(stderr, "{clear}… {}", partial.text)
                }
            }
            AsrUpdate::Closed(_) => write!(stderr, "{clear}"),
            _ => Ok(()),
        };
        let _ = stderr.flush();
        matches!(update, AsrUpdate::Closed(_))
    }
}

/// Shows updates until the session closes or `deadline` passes (then the
/// session fails with `DeadlineExceeded`).
pub(crate) fn show_until_done(
    mut updates: AsrUpdates,
    stderr: &mut dyn Write,
    interactive: bool,
    session: &AsrSession,
    deadline: Instant,
) {
    let mut display = Display {
        stderr,
        interactive,
        partial_shown: None,
    };
    loop {
        let update = match updates.recv(deadline) {
            Ok(update) => update,
            Err(RecvError::Timeout | RecvError::Empty) => {
                // The deadline has passed, so this returns at once, and the
                // session fails as timed out rather than as cancelled.
                let _ = session.finish(deadline);
                continue;
            }
            Err(RecvError::Closed) => break,
        };
        if display.show(&update) {
            break;
        }
    }
}

/// Shows updates until the session closes, for a live session that ends
/// when its input does.
pub(crate) fn show_all(updates: AsrUpdates, stderr: &mut dyn Write, interactive: bool) {
    let mut display = Display {
        stderr,
        interactive,
        partial_shown: None,
    };
    for update in updates {
        if display.show(&update) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use speechkit::asr::{Partial, UtteranceId};

    #[test]
    fn empty_partial_clears_only_the_visible_utterance() {
        let mut output = Vec::new();
        {
            let mut display = Display {
                stderr: &mut output,
                interactive: true,
                partial_shown: None,
            };
            for (id, text) in [(1, "first"), (2, "second"), (1, ""), (2, ""), (2, "")] {
                assert!(!display.show(&AsrUpdate::Partial(Partial {
                    utterance: UtteranceId(id),
                    text: text.into(),
                })));
            }
        }
        assert_eq!(
            String::from_utf8_lossy(&output),
            "… first\r\x1b[K… second\r\x1b[K",
            "clear must remove its own line without drawing an ellipsis"
        );
    }
}
