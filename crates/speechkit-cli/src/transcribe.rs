//! `speechkit transcribe`.

use std::{
    io::Write,
    time::{Duration, Instant},
};

use speechkit::{
    AudioBuffer, SampleRate,
    asr::{AsrEngine, AsrOptions, PushErrorKind},
    audio::{self, DecodeLimits},
};

use crate::{
    BackendArgs, BackendFactory, BackendKind, CliError, TranscribeArgs,
    args::{deadline_after, file_timeout},
    output, progress,
};

pub(crate) fn load(path: &std::path::Path) -> Result<AudioBuffer, CliError> {
    Ok(audio::read(path, DecodeLimits::default())?)
}

pub(crate) fn options(backend: &BackendArgs, accepts_hints: bool) -> AsrOptions {
    let mut options = AsrOptions::default();
    if let Some(language) = &backend.language {
        options = options.with_language(language);
    }
    // Sherpa already consumes hotwords in its model configuration. Gemini
    // accepts session vocabulary; leave the other providers unchanged.
    if accepts_hints
        && matches!(
            backend.backend,
            BackendKind::Gemini | BackendKind::GeminiLive
        )
    {
        options = options.with_hints(backend.hotwords.iter().map(String::as_str));
    }
    options
}

/// Runs `feed` against a session for audio at `rate` while its progress is
/// shown on stderr, then returns the transcript. A `feed` that fails must cancel the
/// session, or the progress display waits for the deadline; its error is
/// returned in place of the session's.
pub(crate) fn with_progress(
    engine: &AsrEngine,
    rate: SampleRate,
    options: AsrOptions,
    stderr: &mut dyn Write,
    interactive: bool,
    deadline: Instant,
    feed: impl FnOnce(&speechkit::asr::AsrSession) -> Result<(), CliError> + Send,
) -> Result<speechkit::asr::Transcript, CliError> {
    let session = engine.start(rate, options, deadline)?;
    let updates = session.updates();
    let pushed = std::thread::scope(|scope| {
        let session = &session;
        let pusher = scope.spawn(move || feed(session));
        progress::show_until_done(updates, stderr, interactive, session, deadline);
        pusher
            .join()
            .unwrap_or_else(|_| Err(CliError::input("the feeding thread panicked")))
    });
    let finished = session.finish(deadline);
    pushed?;
    Ok(finished.map_err(speechkit::SpeechError::from)?)
}

pub(crate) fn transcribe(
    args: &TranscribeArgs,
    backends: &dyn BackendFactory,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    interactive: bool,
) -> Result<(), CliError> {
    let audio = load(&args.file)?;
    let engine = backends.asr(&args.backend)?;
    let deadline = deadline_after(file_timeout(
        args.timeout,
        args.backend.backend,
        audio.duration(),
    ));
    let transcript = with_progress(
        &engine,
        audio.sample_rate,
        options(&args.backend, engine.capabilities().accepts_hints),
        stderr,
        interactive,
        deadline,
        |session| {
            let rate = audio.sample_rate;
            let push = Duration::from_millis(100).min(engine.limits().input_queue);
            let chunk = usize::try_from(rate.frames_in(push))
                .unwrap_or(1_600)
                .max(1);
            for piece in audio.samples.chunks(chunk) {
                match session.push(piece, deadline) {
                    Ok(()) => {}
                    // The deadline passed or the session ended: `finish`
                    // reports why.
                    Err(refused)
                        if matches!(refused.kind, PushErrorKind::Full | PushErrorKind::Closed) =>
                    {
                        break;
                    }
                    Err(refused) => {
                        session.cancel();
                        return Err(CliError::input(format!("cannot transcribe: {refused}")));
                    }
                }
            }
            session.close_input();
            Ok(())
        },
    )?;
    Ok(output::print(&transcript, args.format, stdout)?)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::{Cli, Command};

    #[test]
    fn hotwords_follow_gemini_hint_capability_without_changing_other_providers() {
        for (name, gemini) in [
            ("gemini", true),
            ("gemini-live", true),
            ("sherpa-streaming", false),
            ("sherpa-offline", false),
            ("openai-http", false),
            ("openai-realtime", false),
            ("dashscope", false),
        ] {
            let cli = Cli::try_parse_from([
                "speechkit",
                "transcribe",
                "synthetic.wav",
                "--backend",
                name,
                "--language",
                "ru-RU",
                "--hotwords",
                "speechkit,имя",
            ])
            .unwrap();
            let Command::Transcribe(args) = cli.command else {
                unreachable!()
            };
            for accepts_hints in [false, true] {
                let opts = options(&args.backend, accepts_hints);
                assert_eq!(opts.language.as_deref(), Some("ru-RU"));
                if gemini && accepts_hints {
                    assert_eq!(opts.hints, ["speechkit", "имя"]);
                } else {
                    assert!(opts.hints.is_empty());
                }
            }
        }
    }
}
