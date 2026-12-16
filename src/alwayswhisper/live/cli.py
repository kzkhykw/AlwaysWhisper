"""Live audio captions on Apple Silicon Macs; optional dependencies load at runtime."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import multiprocessing
from pathlib import Path
import platform
import sys
import time

from . import caption_overlay
from .transcript_settings import resolve_transcript_directory, resolve_ui_language
from .terminal_ui import message, print_session_guide
from .transcription_modes import TRANSLATION_MODES

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"
API_DEFAULT_MODEL = "gpt-realtime-whisper"
_ENGINE_DEFAULT_MODELS = {
    "whisper": DEFAULT_MODEL,
    "whisper-api": API_DEFAULT_MODEL,
    "cohere": "CohereLabs/cohere-transcribe-2.0",
}


class _TrackExplicitEngineAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, "_engine_explicit", True)


def _resolve_model(engine, explicit):
    if explicit:
        return explicit
    return _ENGINE_DEFAULT_MODELS[engine]


def _apply_live_settings(args):
    from .live_settings import load_settings
    settings = load_settings()
    if (not getattr(args, "_engine_explicit", False)
            and getattr(args, "engine", "whisper") == "whisper"
            and settings.transcribe_engine == "cohere"):
        if importlib.util.find_spec("transformers") is not None:
            args.engine = "cohere"
        else:
            print("[live-settings] Saved Cohere Transcribe 2 engine requires transformers "
                  "(pip install 'alwayswhisper[cohere]'); falling back to local Whisper.",
                  file=sys.stderr)
    if (not getattr(args, "_engine_explicit", False)
            and getattr(args, "engine", "whisper") == "whisper"
            and settings.transcribe_engine == "whisper-api"):
        from . import openai_realtime_transcriber
        if (importlib.util.find_spec("websockets") is not None
                and openai_realtime_transcriber.resolve_api_key()):
            args.engine = "whisper-api"
        else:
            print("[live-settings] Saved OpenAI Whisper API engine requires websockets and "
                  "OPENAI_API_KEY; falling back to local Whisper.", file=sys.stderr)


def positive_float(value):
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def configure_parser(parser):
    parser.add_argument("--captions", action=argparse.BooleanOptionalAction, default=True,
                        help="show live captions (default on; --no-captions for terminal only)")
    parser.add_argument("--captions-position", choices=caption_overlay.CAPTION_POSITIONS, default=None,
                        help="saved position, initially dynamic-island; free restores the draggable overlay")
    parser.add_argument("--font-size", type=int, choices=range(12, 97), metavar="12..96", default=28,
                        help="initial caption font size; saved size wins on later runs")
    parser.add_argument("--device", help="microphone name or device index")
    parser.add_argument("--audio-source", choices=("mic", "system", "both"), default="mic",
                        help="microphone (default), macOS system audio, or both; works with headphones")
    parser.add_argument("--system-audio-app", action="append", default=[], metavar="BUNDLE_ID",
                        help="capture playback only from this running app (repeatable; e.g. us.zoom.xos)")
    parser.add_argument("--list-devices", action="store_true", help="list microphone devices and exit")
    parser.add_argument("--sample-rate", type=positive_float, default=None)
    parser.add_argument("--engine", choices=list(_ENGINE_DEFAULT_MODELS), default="whisper",
                        action=_TrackExplicitEngineAction,
                        help="transcription engine: whisper (default, local MLX Whisper), "
                             "whisper-api (OpenAI Realtime API streaming word-by-word transcription), "
                             "or cohere (local Cohere Transcribe 2 via transformers, word timestamps)")
    parser.add_argument("--model", default=None,
                        help="ASR model id; default depends on --engine "
                             f"(whisper: {DEFAULT_MODEL}; whisper-api: {API_DEFAULT_MODEL}, "
                             "also supports gpt-4o-transcribe / gpt-4o-mini-transcribe / whisper-1)")
    parser.add_argument("--display", choices=("word", "sentence"), default="word",
                        help="display granularity: word (default; streams incremental deltas with "
                             "whisper-api) or sentence")
    parser.add_argument("--api-delay", choices=("minimal", "low", "medium", "high", "xhigh"),
                        default="low",
                        help="OpenAI Realtime streaming delay/accuracy trade-off for "
                             "gpt-realtime-whisper (default: low)")
    parser.add_argument("--language", default="ja",
                        help="ja: Japanese; en: English; en-ja: English to Japanese; "
                             "ja-en: Japanese to English; auto: detect. Press I on the active island to cycle modes")
    parser.add_argument("--async-caption-translation", action=argparse.BooleanOptionalAction, default=True,
                        help="show source captions while local translation runs; Live Input waits for the translation")
    parser.add_argument("--translate-backend", choices=("local", "openrouter"), default=None,
                        help="manual translation backend; automatic caption translation uses local Ollama")
    parser.add_argument("--ui-language", choices=("ja", "en"),
                        help="display language, remembered for future runs / 表示言語（記憶します）")
    parser.add_argument("--glossary", type=Path, help="UTF-8 vocabulary/bias prompt file")
    parser.add_argument("--replacements", type=Path, default=None,
                        help="UTF-8 'heard => written' replacement rules for live captions "
                             "(default: $ALWAYSWHISPER_REPLACEMENTS or "
                             "~/.config/alwayswhisper/replacements.txt)")
    folders = parser.add_mutually_exclusive_group()
    folders.add_argument("--transcript-dir", type=Path,
                         help="transcript folder for this run (otherwise use the remembered folder)")
    folders.add_argument("--choose-transcript-dir", action="store_true",
                         help="choose and remember a transcript folder in the terminal")
    parser.add_argument("--gate", type=positive_float, default=.006, help="speech detection RMS threshold")
    parser.add_argument("--max-sec", type=positive_float, default=8, help="maximum speech segment duration")
    parser.add_argument("--silence-sec", type=positive_float, default=.7, help="pause duration to end a segment")
    parser.add_argument("--demo", action="store_true", help="preview captions without a microphone or ASR model")
    parser.set_defaults(func=run)
    return parser


def print_startup(args, directory, microphone, prompt):
    engine = getattr(args, "engine", "whisper")
    model = _resolve_model(engine, args.model)
    print_session_guide(
        args.ui_language or "en", directory=directory, command="alwayswhisper live",
        recognition_language=args.language, microphone=microphone, model=model,
        prompt=prompt, prompt_file=args.glossary,
        async_caption_translation=(args.captions and args.async_caption_translation
                                   and args.language in TRANSLATION_MODES),
        streaming_api=(engine == "whisper-api"))


@contextmanager
def session_lock():
    """Prevent two writers from appending to the same daily transcript."""
    import fcntl
    path = Path.home() / ".config/alwayswhisper/live.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("AlwaysWhisper live is already running; stop it before starting another session.") from None
        try:
            yield
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


class _MicrophoneTap:
    """The same chunk callback contract as SystemAudioTap, opened on entry only."""

    def __init__(self, sd, device, sr):
        self.sd, self.device, self.sr = sd, device, sr
        self.on_chunk = None
        self.stream = None

    def _callback(self, indata, frames, timing, status):
        if self.on_chunk is not None:
            self.on_chunk(indata[:, 0].copy())

    def __enter__(self):
        self.stream = self.sd.InputStream(device=self.device, channels=1, samplerate=self.sr,
                                          dtype="float32", callback=self._callback)
        try:
            self.stream.__enter__()
        except BaseException as exc:
            self.stream.__exit__(type(exc), exc, exc.__traceback__)
            self.stream = None
            raise
        return self

    def __exit__(self, *exc):
        if self.stream is not None:
            self.stream.__exit__(*exc)
            self.stream = None
        return False


def run(args):
    if sys.platform != "darwin":
        raise RuntimeError("Live captions require macOS. File transcription remains available on this platform.")
    if args.system_audio_app and args.audio_source == "mic":
        raise ValueError("--system-audio-app requires --audio-source system or both")
    if args.audio_source != "mic" and args.sample_rate not in (None, 48000):
        raise ValueError("System audio uses 48000 Hz; omit --sample-rate or set it to 48000")
    if args.demo:
        caption_overlay._require_appkit()
        caption_overlay._run_demo(args.font_size, position=args.captions_position)
        return
    sd = None
    if args.audio_source != "system" or args.list_devices:
        try:
            import sounddevice as sd
        except ImportError:
            raise RuntimeError("Install microphone support with: pip install 'alwayswhisper[live]'") from None
    if args.list_devices:
        print(sd.query_devices())
        return
    _apply_live_settings(args)
    engine = getattr(args, "engine", "whisper")
    model = _resolve_model(engine, args.model)
    if engine == "whisper-api":
        from . import openai_realtime_transcriber
        if importlib.util.find_spec("websockets") is None:
            raise RuntimeError("Install OpenAI Realtime support with: pip install 'alwayswhisper[api]'")
        if not openai_realtime_transcriber.resolve_api_key():
            raise RuntimeError("OPENAI_API_KEY is not set (add it to your environment or .env)")
    elif engine == "cohere":
        if importlib.util.find_spec("transformers") is None:
            raise RuntimeError("Cohere Transcribe 2 needs transformers. Install with: "
                               "pip install 'alwayswhisper[cohere]'")
        if importlib.util.find_spec("mlx_whisper") is None:
            # Cohere falls back to local MLX Whisper if its model cannot load.
            print("[live] mlx_whisper is not installed; Cohere cannot fall back to Whisper "
                  "if it fails to load.", file=sys.stderr)
    else:
        if platform.machine() != "arm64":
            raise RuntimeError("Live transcription uses MLX Whisper and requires Apple Silicon.")
        if importlib.util.find_spec("mlx_whisper") is None:
            raise RuntimeError("Install local ASR with: pip install 'alwayswhisper[live]'")
    if args.captions:
        caption_overlay._require_appkit()
    device = int(args.device) if args.device and args.device.isdecimal() else args.device
    info = sd.query_devices(device, "input") if args.audio_source != "system" else None
    sr = int(args.sample_rate or info["default_samplerate"]) if args.audio_source == "mic" else 48000
    prompt = args.glossary.expanduser().read_text(encoding="utf-8").strip() if args.glossary else None
    from .live_transcriber import LiveTranscriber
    with session_lock():
        args.ui_language = resolve_ui_language(args.ui_language)
        directory = resolve_transcript_directory(args.transcript_dir, choose=args.choose_transcript_dir,
                                                 ui_language=args.ui_language)
        if args.audio_source == "mic":
            tap = _MicrophoneTap(sd, device, sr)
            source_name = info["name"]
        else:
            from .system_audio import SystemAudioTap
            factory = (lambda: _MicrophoneTap(sd, device, sr)) if args.audio_source == "both" else None
            tap = SystemAudioTap(microphone_factory=factory, app_ids=args.system_audio_app)
            source_name = "内部音声" if args.ui_language == "ja" else "System audio"
            if factory:
                source_name += " + " + info["name"]
            if args.system_audio_app:
                source_name += " (" + ", ".join(args.system_audio_app) + ")"
        health_check = getattr(tap, "raise_if_failed", None)
        display_queue = multiprocessing.get_context("spawn").Queue(maxsize=512) if args.captions else None
        transcriber = LiveTranscriber(
            sr, model, None if args.language == "auto" else args.language,
            str(directory), prompt=prompt, engine=engine,
            display_mode=getattr(args, "display", "word"),
            display_queue=display_queue, gate=args.gate,
            max_sec=args.max_sec, silence_sec=args.silence_sec,
            translate_backend="local",
            replacements_file=args.replacements,
            async_caption_translation=args.captions and args.async_caption_translation,
            api_delay=getattr(args, "api_delay", "low"),
        )
        tap.on_chunk = transcriber.feed
        try:
            print_startup(args, directory, source_name, prompt)
            transcriber.start()
            with tap:
                if args.captions:
                    caption_overlay.run_console_overlay(
                        display_queue, font_size=args.font_size, position=args.captions_position,
                        level_source=transcriber.get_audio_level,
                        translate_backend=args.translate_backend,
                        auto_translate=args.async_caption_translation, language=args.language,
                        language_change=getattr(transcriber, "set_language", None),
                        language_source=getattr(transcriber, "get_language", None),
                        engine=engine,
                        engine_change=getattr(transcriber, "set_engine", None),
                        engine_source=getattr(transcriber, "get_engine", None),
                        health_check=health_check,
                    )
                else:
                    while True:
                        if health_check:
                            health_check()
                        time.sleep(.25)
        except KeyboardInterrupt:
            pass
        finally:
            print(message(args.ui_language, "finishing"), flush=True)
            summary = transcriber.stop()
            if display_queue is not None:
                display_queue.close()
            print(message(args.ui_language, "save_folder", path=directory))
            if summary.get("md_path"):
                print(message(args.ui_language, "notes", path=summary['md_path']))
            print(message(args.ui_language, "session", path=summary['jsonl_path']))


def main(argv=None):
    parser = configure_parser(argparse.ArgumentParser(description=__doc__))
    try:
        run(parser.parse_args(argv))
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
