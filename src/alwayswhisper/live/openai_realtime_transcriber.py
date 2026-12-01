"""OpenAI Realtime API streaming transcription backend for live captions.

Connects to OpenAI's GA Realtime transcription WebSocket endpoint
(`wss://api.openai.com/v1/realtime?intent=transcription`) and streams live PCM16
24kHz audio so recognized text deltas appear incrementally as the speaker talks.

Supported models:
  - `gpt-realtime-whisper` (default): streaming Whisper with tunable `delay`
    (`minimal` | `low` | `medium` | `high` | `xhigh`). Requires
    `turn_detection: null` and omits `prompt`; this module drives turn commits
    with a client-side `StreamingSpeechGate` so silent periods do not incur
    audio-duration billing while speech streams immediately chunk-by-chunk.
  - `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1`, etc.: uses
    server-side VAD (`server_vad`), near-field noise reduction, and optional
    glossary `prompt`, emitting incremental `delta` events as turns decode.

All pure helpers (resampling, PCM16 encoding, session payload construction,
`StreamingSpeechGate`, `RealtimeTranscriptTracker`, and event routing) are free
of network/WebSocket dependencies so they are unit-tested deterministically.
"""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from dataclasses import dataclass, field
import json
import os
import queue
import sys
import time
from typing import Any, Callable

import numpy as np

from . import translator
from .transcription_modes import LANGUAGE_MODES, TRANSLATION_MODES, recognition_language


DEFAULT_MODEL = "gpt-realtime-whisper"
DEFAULT_DELAY = "low"
SUPPORTED_DELAYS = ("minimal", "low", "medium", "high", "xhigh")
STREAMING_NO_VAD_MODELS = frozenset({"gpt-realtime-whisper"})

API_SAMPLE_RATE = 24000
API_KEY_ENV = "OPENAI_API_KEY"
REALTIME_WS_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
DEFAULT_ENV_FILE = translator.DEFAULT_ENV_FILE

# Minimum buffered audio (seconds at 24kHz) before sending input_audio_buffer.commit.
# OpenAI rejects commits shorter than 100ms with `input_audio_buffer_commit_empty`.
MIN_COMMIT_AUDIO_SEC = 0.12

# Reconnection backoff bounds for transient WebSocket disconnects / max session age.
RECONNECT_INITIAL_SEC = 0.5
RECONNECT_MAX_SEC = 10.0

# Hysteresis ratio matching live_transcriber.STAY_GATE_RATIO.
STAY_GATE_RATIO = 0.5


def resolve_api_key(env=None, env_file=DEFAULT_ENV_FILE) -> str | None:
    """Read OPENAI_API_KEY from `env` (default os.environ), then `.env`."""
    source = os.environ if env is None else env
    value = source.get(API_KEY_ENV)
    if value and value.strip():
        return value.strip()
    if not env_file:
        return None
    try:
        with open(env_file, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, val = line.split("=", 1)
                if key.strip() != API_KEY_ENV:
                    continue
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                return val.strip() or None
    except OSError:
        return None
    return None


def uses_client_vad(model: str) -> bool:
    """True for models (such as `gpt-realtime-whisper`) that forbid server VAD."""
    return (model or DEFAULT_MODEL) in STREAMING_NO_VAD_MODELS


def validate_delay(delay: str | None) -> str:
    """Validate and normalize a `gpt-realtime-whisper` delay setting."""
    if delay is None:
        return DEFAULT_DELAY
    if delay not in SUPPORTED_DELAYS:
        raise ValueError(
            f"Unsupported transcribe api delay {delay!r}; choose from {', '.join(SUPPORTED_DELAYS)}"
        )
    return delay


def resample_to_24k(x, sr: int) -> np.ndarray:
    """Linear-resample 1-D float32 `x` at `sr` Hz to 24000 Hz (Realtime PCM16 rate)."""
    x = np.asarray(x, dtype=np.float32)
    if sr == API_SAMPLE_RATE:
        return x.copy()
    n_in = len(x)
    if n_in == 0:
        return np.zeros(0, dtype=np.float32)
    n_out = max(1, int(round(n_in * float(API_SAMPLE_RATE) / float(sr))))
    src_idx = np.arange(n_in, dtype=np.float64)
    dst_idx = np.arange(n_out, dtype=np.float64) * (float(sr) / float(API_SAMPLE_RATE))
    y = np.interp(dst_idx, src_idx, x.astype(np.float64))
    return y.astype(np.float32)


def float32_to_pcm16_b64(samples_24k: np.ndarray) -> str:
    """Encode 24kHz float32 audio in [-1, 1] as base64 little-endian signed 16-bit PCM."""
    arr = np.asarray(samples_24k, dtype=np.float32)
    if arr.size == 0:
        return ""
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.rint(clipped * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def build_session_update(
    *,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
    prompt: str | None = None,
    delay: str = DEFAULT_DELAY,
    silence_sec: float = 0.4,
    vad_threshold: float = 0.5,
    prefix_padding_ms: int = 300,
) -> dict[str, Any]:
    """Build the GA Realtime `session.update` payload for transcription sessions."""
    transcription: dict[str, Any] = {"model": model}
    rec_lang = recognition_language(language)
    if rec_lang:
        transcription["language"] = rec_lang

    if uses_client_vad(model):
        transcription["delay"] = validate_delay(delay)
        audio_input: dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": API_SAMPLE_RATE},
            "transcription": transcription,
            "turn_detection": None,
        }
    else:
        if prompt and prompt.strip():
            transcription["prompt"] = prompt.strip()
        audio_input = {
            "format": {"type": "audio/pcm", "rate": API_SAMPLE_RATE},
            "noise_reduction": {"type": "near_field"},
            "transcription": transcription,
            "turn_detection": {
                "type": "server_vad",
                "threshold": float(vad_threshold),
                "prefix_padding_ms": int(prefix_padding_ms),
                "silence_duration_ms": max(100, int(round(float(silence_sec) * 1000.0))),
            },
        }

    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {"input": audio_input},
        },
    }


def build_audio_append_event(audio_b64: str) -> dict[str, str]:
    return {"type": "input_audio_buffer.append", "audio": audio_b64}


def build_audio_commit_event() -> dict[str, str]:
    return {"type": "input_audio_buffer.commit"}


def build_audio_clear_event() -> dict[str, str]:
    return {"type": "input_audio_buffer.clear"}


@dataclass
class GateAction:
    """One action emitted by `StreamingSpeechGate` for the WebSocket sender."""

    kind: str  # "append" | "commit" | "clear"
    samples: np.ndarray | None = None  # device-rate float32 (for "append")
    start_s: float = 0.0
    end_s: float = 0.0
    wall_start: float | None = None
    wall_end: float | None = None


class StreamingSpeechGate:
    """Low-latency client-side speech gate for streaming models without server VAD.

    Unlike `SegmentBuffer` (which buffers an entire utterance and emits it only
    after silence), this gate streams audio chunks immediately once speech starts:
      - While idle: keeps a rolling `pre_roll_sec` buffer and emits nothing.
      - On speech entry: emits `"append"` for buffered pre-roll + current chunk.
      - While active: emits `"append"` for every chunk immediately so the server
        can push live `delta` tokens while the user is still speaking.
      - On trailing silence (`silence_sec`) or `max_sec`: emits `"commit"` if
        enough speech accumulated (`min_speech_sec` and `MIN_COMMIT_AUDIO_SEC`),
        otherwise `"clear"` to discard transient clicks.
    """

    def __init__(
        self,
        sr: int,
        *,
        silence_sec: float = 0.4,
        min_speech_sec: float = 0.2,
        max_sec: float = 8.0,
        pre_roll_sec: float = 0.3,
        gate: float = 0.004,
    ):
        self.sr = int(sr)
        self.silence_sec = float(silence_sec)
        self.min_speech_sec = float(min_speech_sec)
        self.max_sec = float(max_sec)
        self.pre_roll_sec = float(pre_roll_sec)
        self.gate = float(gate)

        self._max_samples = int(round(self.max_sec * self.sr))
        self._preroll_n = int(round(self.pre_roll_sec * self.sr))
        self._min_commit_samples = int(round(MIN_COMMIT_AUDIO_SEC * self.sr))

        self._floor = 0.005
        self._speaking = False
        self._active = False
        self._total = 0

        self._last_wall: float | None = None
        self._last_wall_pos = 0

        self._active_start = 0
        self._active_len = 0
        self._speech_len = 0
        self._silence_len = 0

        self._pre_chunks: list[np.ndarray] = []
        self._pre_len = 0

    @property
    def pos_s(self) -> float:
        return self._total / float(self.sr)

    @property
    def active(self) -> bool:
        return self._active

    def wall_of(self, pos: int) -> float | None:
        if self._last_wall is None:
            return None
        return self._last_wall + (pos - self._last_wall_pos) / float(self.sr)

    @property
    def wall_now(self) -> float | None:
        return self.wall_of(self._total)

    def _pre_push(self, chunk: np.ndarray) -> None:
        self._pre_chunks.append(chunk)
        self._pre_len += len(chunk)
        while self._pre_chunks and self._pre_len - len(self._pre_chunks[0]) >= self._preroll_n:
            self._pre_len -= len(self._pre_chunks.pop(0))

    def _take_preroll(self) -> list[np.ndarray]:
        out = self._pre_chunks
        self._pre_chunks = []
        self._pre_len = 0
        return out

    def _finalize_active(self) -> GateAction | None:
        if not self._active:
            return None
        start_pos = self._active_start
        end_pos = self._total
        speech_len = self._speech_len
        active_len = self._active_len

        self._active = False
        self._speaking = False
        self._active_len = 0
        self._speech_len = 0
        self._silence_len = 0

        enough_speech = speech_len >= int(round(self.min_speech_sec * self.sr))
        enough_audio = active_len >= self._min_commit_samples
        if enough_speech and enough_audio:
            return GateAction(
                kind="commit",
                start_s=start_pos / float(self.sr),
                end_s=end_pos / float(self.sr),
                wall_start=self.wall_of(start_pos),
                wall_end=self.wall_of(end_pos),
            )
        return GateAction(kind="clear")

    def push(self, chunk: np.ndarray, *, wall: float | None = None) -> list[GateAction]:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = len(chunk)
        if n == 0:
            return []

        chunk_start = self._total
        self._total += n
        if wall is not None:
            self._last_wall = wall
            self._last_wall_pos = self._total

        rms = float(np.sqrt(np.mean(chunk * chunk)))
        enter_thr = max(self._floor * 4.0, self.gate)
        stay_thr = max(self._floor * 2.0, self.gate * STAY_GATE_RATIO)
        if not self._speaking:
            self._speaking = rms >= enter_thr
        else:
            self._speaking = rms >= stay_thr

        if not self._speaking:
            self._floor = 0.995 * self._floor + 0.005 * rms

        actions: list[GateAction] = []
        if not self._active:
            if not self._speaking:
                self._pre_push(chunk)
                return actions
            preroll = self._take_preroll()
            pre_samples = sum(len(c) for c in preroll)
            self._active = True
            self._active_start = max(0, chunk_start - pre_samples)
            self._active_len = pre_samples + n
            self._speech_len = n
            self._silence_len = 0
            combined = np.concatenate(preroll + [chunk]) if preroll else chunk
            actions.append(GateAction(kind="append", samples=combined))
        else:
            actions.append(GateAction(kind="append", samples=chunk))
            self._active_len += n
            if self._speaking:
                self._speech_len += n
                self._silence_len = 0
            else:
                self._silence_len += n

        if self._active_len >= self._max_samples:
            end_action = self._finalize_active()
            if end_action is not None:
                actions.append(end_action)
        elif self._silence_len >= int(round(self.silence_sec * self.sr)):
            end_action = self._finalize_active()
            if end_action is not None:
                actions.append(end_action)

        return actions

    def flush(self) -> GateAction | None:
        return self._finalize_active()


@dataclass
class TrackedUtterance:
    """In-flight Realtime transcription item keyed by server `item_id`."""

    utterance_id: int
    item_id: str
    start_s: float = 0.0
    end_s: float = 0.0
    wall_start: float | None = None
    wall_end: float | None = None
    deltas: list[str] = field(default_factory=list)
    streamed_any: bool = False


class RealtimeTranscriptTracker:
    """Pure state machine turning OpenAI Realtime server events into utterances."""

    def __init__(self, start_utterance_id: int = 0):
        self._next_utterance_id = int(start_utterance_id)
        self._items: dict[str, TrackedUtterance] = {}
        self._pending_timings: deque[dict[str, Any]] = deque()
        self._active_vad_start: dict[str, Any] | None = None

    @property
    def in_flight_count(self) -> int:
        return len(self._items) + len(self._pending_timings)

    def note_client_commit(
        self,
        *,
        start_s: float,
        end_s: float,
        wall_start: float | None = None,
        wall_end: float | None = None,
    ) -> None:
        self._pending_timings.append(
            {
                "start_s": float(start_s),
                "end_s": float(end_s),
                "wall_start": wall_start,
                "wall_end": wall_end,
            }
        )

    def on_speech_started(self, *, pos_s: float, wall_now: float | None = None) -> None:
        self._active_vad_start = {"start_s": float(pos_s), "wall_start": wall_now}

    def on_speech_stopped(self, *, pos_s: float, wall_now: float | None = None) -> None:
        started = self._active_vad_start or {"start_s": float(pos_s), "wall_start": wall_now}
        self._active_vad_start = None
        self._pending_timings.append(
            {
                "start_s": float(started["start_s"]),
                "end_s": float(pos_s),
                "wall_start": started.get("wall_start"),
                "wall_end": wall_now,
            }
        )

    def _get_or_create(
        self,
        item_id: str,
        *,
        pos_s: float = 0.0,
        wall_now: float | None = None,
    ) -> TrackedUtterance:
        item = self._items.get(item_id)
        if item is not None:
            return item
        self._next_utterance_id += 1
        timing = self._pending_timings.popleft() if self._pending_timings else None
        if timing is not None:
            item = TrackedUtterance(
                utterance_id=self._next_utterance_id,
                item_id=item_id,
                start_s=timing["start_s"],
                end_s=timing["end_s"],
                wall_start=timing["wall_start"],
                wall_end=timing["wall_end"],
            )
        else:
            start_s = (
                float(self._active_vad_start["start_s"])
                if self._active_vad_start is not None
                else float(pos_s)
            )
            wall_start = (
                self._active_vad_start.get("wall_start")
                if self._active_vad_start is not None
                else wall_now
            )
            item = TrackedUtterance(
                utterance_id=self._next_utterance_id,
                item_id=item_id,
                start_s=start_s,
                end_s=float(pos_s),
                wall_start=wall_start,
                wall_end=wall_now,
            )
        self._items[item_id] = item
        return item

    def on_committed(
        self,
        item_id: str,
        *,
        pos_s: float = 0.0,
        wall_now: float | None = None,
    ) -> TrackedUtterance:
        item = self._get_or_create(item_id, pos_s=pos_s, wall_now=wall_now)
        if self._pending_timings and item.end_s <= item.start_s:
            timing = self._pending_timings.popleft()
            item.start_s = timing["start_s"]
            item.end_s = timing["end_s"]
            item.wall_start = timing["wall_start"]
            item.wall_end = timing["wall_end"]
        return item

    def on_delta(
        self,
        item_id: str,
        delta: str,
        *,
        pos_s: float = 0.0,
        wall_now: float | None = None,
    ) -> tuple[TrackedUtterance, str] | None:
        if not item_id or not delta:
            return None
        item = self._get_or_create(item_id, pos_s=pos_s, wall_now=wall_now)
        item.deltas.append(delta)
        item.streamed_any = True
        return item, delta

    def on_completed(
        self,
        item_id: str,
        transcript: str,
        *,
        pos_s: float = 0.0,
        wall_now: float | None = None,
    ) -> tuple[TrackedUtterance, str, str]:
        """Finalize `item_id` and return `(item, streamed_text, final_text)`."""
        item = self._get_or_create(item_id, pos_s=pos_s, wall_now=wall_now)
        self._items.pop(item_id, None)
        if item.end_s < item.start_s or item.end_s == 0.0:
            item.end_s = max(item.start_s, float(pos_s))
        if item.wall_end is None and wall_now is not None:
            item.wall_end = wall_now
        streamed = "".join(item.deltas)
        final = (transcript or "").strip() or streamed.strip()
        return item, streamed, final

    def on_failed(self, item_id: str) -> TrackedUtterance | None:
        return self._items.pop(item_id, None)


def _is_benign_error(event: dict[str, Any]) -> bool:
    err = event.get("error") if isinstance(event.get("error"), dict) else {}
    code = str(err.get("code") or "")
    return code in {
        "input_audio_buffer_commit_empty",
        "conversation_already_has_active_response",
    }


def _is_fatal_auth_error(event: dict[str, Any]) -> bool:
    err = event.get("error") if isinstance(event.get("error"), dict) else {}
    code = str(err.get("code") or "")
    err_type = str(err.get("type") or "")
    return code in {"invalid_api_key", "insufficient_quota"} or err_type == "authentication_error"


def _format_error_event(event: dict[str, Any]) -> str:
    err = event.get("error") if isinstance(event.get("error"), dict) else {}
    code = err.get("code")
    msg = err.get("message") or str(event)
    return f"{code}: {msg}" if code else str(msg)


async def _default_ws_connect(api_key: str, url: str = REALTIME_WS_URL):
    import websockets.asyncio.client as ws_client

    return await ws_client.connect(
        url,
        additional_headers={"Authorization": f"Bearer {api_key}"},
        max_size=16 * 1024 * 1024,
        ping_interval=20,
        ping_timeout=20,
    )


def run_realtime_worker(
    q,
    cfg: dict[str, Any],
    *,
    display_q=None,
    language_state=None,
    writer=None,
    emit_display: Callable[[Any, tuple], None] | None = None,
    clean_text_fn: Callable[[str], str] | None = None,
    translate_fn: Callable[..., str] | None = None,
    ws_connect: Callable[[str, str], Any] | None = None,
    close_writer: bool = True,
) -> str | None:
    """Run the OpenAI Realtime streaming transcription worker loop.

    Returns `None` on shutdown/fatal stop, or the target engine name when a live
    `("set_engine", target)` switch is requested.
    """
    return asyncio.run(
        _run_realtime_worker_async(
            q,
            cfg,
            display_q=display_q,
            language_state=language_state,
            writer=writer,
            emit_display=emit_display,
            clean_text_fn=clean_text_fn,
            translate_fn=translate_fn,
            ws_connect=ws_connect or _default_ws_connect,
            close_writer=close_writer,
        )
    )


async def _run_realtime_worker_async(
    q,
    cfg: dict[str, Any],
    *,
    display_q=None,
    language_state=None,
    writer=None,
    emit_display: Callable[[Any, tuple], None] | None = None,
    clean_text_fn: Callable[[str], str] | None = None,
    translate_fn: Callable[..., str] | None = None,
    ws_connect: Callable[[str, str], Any] = _default_ws_connect,
    close_writer: bool = True,
) -> str | None:
    from .live_transcriber import SWITCHABLE_ENGINES

    api_key = cfg.get("api_key") or resolve_api_key()
    if not api_key:
        print(
            "[transcribe] OPENAI_API_KEY is not set; cannot connect to OpenAI Realtime API.",
            file=sys.stderr,
            flush=True,
        )
        return None

    model = cfg.get("model") or DEFAULT_MODEL
    delay = validate_delay(cfg.get("api_delay", DEFAULT_DELAY))
    client_vad = uses_client_vad(model)
    ws_url = cfg.get("ws_url") or REALTIME_WS_URL
    streaming_words = cfg.get("display_mode", "word") == "word"

    gate = StreamingSpeechGate(
        cfg["sr"],
        silence_sec=cfg.get("silence_sec", 0.4),
        min_speech_sec=cfg.get("min_speech_sec", 0.2),
        max_sec=cfg.get("max_sec", 8.0),
        pre_roll_sec=cfg.get("pre_roll_sec", 0.3),
        gate=cfg.get("gate", 0.004),
    )
    tracker = RealtimeTranscriptTracker()

    total_samples = 0
    last_wall: float | None = None
    last_wall_pos = 0
    display_line_open = False
    ready_announced = False
    shutdown_requested = False
    fatal_error = False
    switch_to_engine: str | None = None

    def _pos_s() -> float:
        return gate.pos_s if client_vad else (total_samples / float(cfg["sr"]))

    def _wall_now() -> float | None:
        if client_vad:
            return gate.wall_now
        if last_wall is None:
            return None
        return last_wall + (total_samples - last_wall_pos) / float(cfg["sr"])

    def _emit(event: tuple) -> None:
        if emit_display is not None:
            emit_display(display_q, event)

    def _current_session_payload() -> dict[str, Any]:
        return build_session_update(
            model=model,
            language=cfg.get("language"),
            prompt=cfg.get("prompt"),
            delay=delay,
            silence_sec=cfg.get("silence_sec", 0.4),
        )

    def _handle_server_event(event: dict[str, Any]) -> None:
        nonlocal display_line_open, ready_announced, fatal_error
        etype = event.get("type")
        if etype in ("session.created", "session.updated"):
            if not ready_announced:
                ready_announced = True
                print("[transcribe] model ready", flush=True)
            return

        if etype == "input_audio_buffer.speech_started":
            tracker.on_speech_started(pos_s=_pos_s(), wall_now=_wall_now())
            return

        if etype == "input_audio_buffer.speech_stopped":
            tracker.on_speech_stopped(pos_s=_pos_s(), wall_now=_wall_now())
            return

        if etype == "input_audio_buffer.committed":
            item_id = event.get("item_id")
            if item_id:
                tracker.on_committed(item_id, pos_s=_pos_s(), wall_now=_wall_now())
            return

        if etype == "conversation.item.input_audio_transcription.delta":
            item_id = event.get("item_id") or ""
            delta = event.get("delta") or ""
            res = tracker.on_delta(item_id, delta, pos_s=_pos_s(), wall_now=_wall_now())
            if res is None:
                return
            item, chunk_text = res
            if streaming_words:
                print(chunk_text, end="", flush=True)
                _emit(("chunk", chunk_text, item.utterance_id))
                display_line_open = True
            return

        if etype == "conversation.item.input_audio_transcription.completed":
            item_id = event.get("item_id") or ""
            raw_transcript = event.get("transcript") or ""
            item, streamed_text, final_raw = tracker.on_completed(
                item_id, raw_transcript, pos_s=_pos_s(), wall_now=_wall_now()
            )
            text = clean_text_fn(final_raw) if clean_text_fn is not None else final_raw.strip()
            if not text:
                if display_line_open:
                    print(flush=True)
                    _emit(("eos",))
                    display_line_open = False
                return

            sync_translate = (
                translate_fn is not None
                and cfg.get("language") in TRANSLATION_MODES
                and not cfg.get("async_caption_translation")
            )
            display_text = (
                translate_fn(text, cfg["language"], cfg.get("translate_backend"))
                if sync_translate
                else text
            )

            if streaming_words and item.streamed_any:
                if display_text != streamed_text:
                    _emit(("replace", display_text, item.utterance_id))
                if display_line_open:
                    print(flush=True)
                    display_line_open = False
                if sync_translate and display_text != text:
                    print(f"→ {display_text}", flush=True)
                _emit(("eos",))
            else:
                if display_line_open:
                    print(flush=True)
                    _emit(("eos",))
                    display_line_open = False
                print(display_text, flush=True)
                _emit(("chunk", display_text, item.utterance_id))
                _emit(("eos",))

            if writer is not None:
                writer.write(
                    item.start_s,
                    item.end_s,
                    text,
                    wall_start=item.wall_start,
                    wall_end=item.wall_end,
                )
            return

        if etype == "conversation.item.input_audio_transcription.failed":
            item_id = event.get("item_id") or ""
            tracker.on_failed(item_id)
            print(
                f"[transcribe] realtime transcription failed: {_format_error_event(event)}",
                file=sys.stderr,
                flush=True,
            )
            return

        if etype == "error":
            if _is_benign_error(event):
                return
            msg = _format_error_event(event)
            print(f"[transcribe] OpenAI Realtime error: {msg}", file=sys.stderr, flush=True)
            if _is_fatal_auth_error(event):
                fatal_error = True
            return

    async def _send_json(ws, payload: dict[str, Any]) -> None:
        await ws.send(json.dumps(payload, ensure_ascii=False))

    async def _send_gate_action(ws, action: GateAction) -> None:
        if action.kind == "append" and action.samples is not None:
            audio_24k = resample_to_24k(action.samples, cfg["sr"])
            b64 = float32_to_pcm16_b64(audio_24k)
            if b64:
                await _send_json(ws, build_audio_append_event(b64))
        elif action.kind == "commit":
            tracker.note_client_commit(
                start_s=action.start_s,
                end_s=action.end_s,
                wall_start=action.wall_start,
                wall_end=action.wall_end,
            )
            await _send_json(ws, build_audio_commit_event())
        elif action.kind == "clear":
            await _send_json(ws, build_audio_clear_event())

    backoff = RECONNECT_INITIAL_SEC
    try:
        while not shutdown_requested and not fatal_error and switch_to_engine is None:
            try:
                ws = await ws_connect(api_key, ws_url)
            except Exception as exc:
                print(
                    f"[transcribe] OpenAI Realtime connection failed ({exc}); "
                    f"retrying in {backoff:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                end_wait = time.monotonic() + backoff
                while time.monotonic() < end_wait:
                    try:
                        item = q.get_nowait()
                        if item is None:
                            shutdown_requested = True
                            break
                        if (
                            isinstance(item, tuple)
                            and len(item) == 2
                            and item[0] == "set_engine"
                            and item[1] in SWITCHABLE_ENGINES
                            and item[1] != "whisper-api"
                        ):
                            switch_to_engine = item[1]
                            break
                    except queue.Empty:
                        await asyncio.sleep(0.05)
                backoff = min(RECONNECT_MAX_SEC, backoff * 2.0)
                continue

            backoff = RECONNECT_INITIAL_SEC
            try:
                await _send_json(ws, _current_session_payload())

                async def _recv_loop() -> None:
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8", errors="replace")
                        try:
                            event = json.loads(raw)
                        except ValueError:
                            continue
                        if isinstance(event, dict):
                            _handle_server_event(event)
                            if fatal_error:
                                return

                async def _send_loop() -> None:
                    nonlocal total_samples, last_wall, last_wall_pos
                    nonlocal display_line_open, shutdown_requested, switch_to_engine
                    while not shutdown_requested and not fatal_error and switch_to_engine is None:
                        processed = False
                        while True:
                            try:
                                item = q.get_nowait()
                            except queue.Empty:
                                break
                            processed = True
                            if item is None:
                                shutdown_requested = True
                                if client_vad:
                                    final_action = gate.flush()
                                    if final_action is not None:
                                        await _send_gate_action(ws, final_action)
                                grace_deadline = time.monotonic() + 2.0
                                while tracker.in_flight_count > 0 and time.monotonic() < grace_deadline:
                                    await asyncio.sleep(0.05)
                                return

                            if (
                                isinstance(item, tuple)
                                and len(item) == 2
                                and isinstance(item[0], str)
                                and item[0] == "set_engine"
                            ):
                                new_engine = item[1]
                                if new_engine not in SWITCHABLE_ENGINES:
                                    continue
                                if new_engine == "whisper-api":
                                    _emit(("engine", "whisper-api"))
                                    continue
                                if client_vad:
                                    final_action = gate.flush()
                                    if final_action is not None:
                                        await _send_gate_action(ws, final_action)
                                grace_deadline = time.monotonic() + 1.5
                                while tracker.in_flight_count > 0 and time.monotonic() < grace_deadline:
                                    await asyncio.sleep(0.05)
                                switch_to_engine = new_engine
                                return

                            if (
                                isinstance(item, tuple)
                                and len(item) == 2
                                and isinstance(item[0], str)
                                and item[0] == "set_language"
                            ):
                                new_lang = item[1]
                                if new_lang not in LANGUAGE_MODES:
                                    continue
                                if client_vad:
                                    final_action = gate.flush()
                                    if final_action is not None:
                                        await _send_gate_action(ws, final_action)
                                if display_line_open:
                                    print(flush=True)
                                    display_line_open = False
                                _emit(("eos",))
                                cfg["language"] = new_lang
                                cfg["async_caption_translation"] = bool(
                                    cfg.get(
                                        "async_caption_translation_enabled",
                                        cfg.get("async_caption_translation"),
                                    )
                                    and new_lang in TRANSLATION_MODES
                                )
                                if writer is not None:
                                    writer.set_language(new_lang)
                                await _send_json(ws, _current_session_payload())
                                _emit(("language", new_lang))
                                if language_state is not None:
                                    language_state.value = LANGUAGE_MODES.index(new_lang) + 1
                                print(
                                    f"[transcribe] language → {new_lang}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                continue

                            if isinstance(item, tuple):
                                chunk, wall = item
                            else:
                                chunk, wall = item, None

                            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                            if arr.size == 0:
                                continue

                            if client_vad:
                                for action in gate.push(arr, wall=wall):
                                    await _send_gate_action(ws, action)
                            else:
                                total_samples += arr.size
                                if wall is not None:
                                    last_wall = wall
                                    last_wall_pos = total_samples
                                audio_24k = resample_to_24k(arr, cfg["sr"])
                                b64 = float32_to_pcm16_b64(audio_24k)
                                if b64:
                                    await _send_json(ws, build_audio_append_event(b64))

                            if writer is not None:
                                wall_now = _wall_now()
                                if wall_now is not None:
                                    writer.maybe_flush(_pos_s(), wall_now=wall_now)
                                else:
                                    writer.maybe_flush(_pos_s())

                        if not processed:
                            await asyncio.sleep(0.015)

                recv_task = asyncio.create_task(_recv_loop())
                send_task = asyncio.create_task(_send_loop())
                done, pending = await asyncio.wait(
                    {recv_task, send_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                for task in done:
                    exc = task.exception()
                    if exc is not None and not shutdown_requested and switch_to_engine is None:
                        raise exc
                if not shutdown_requested and not fatal_error and switch_to_engine is None:
                    print(
                        f"[transcribe] OpenAI Realtime session closed; reconnecting in {backoff:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(RECONNECT_MAX_SEC, backoff * 2.0)
            except Exception as exc:
                if not shutdown_requested and not fatal_error and switch_to_engine is None:
                    print(
                        f"[transcribe] OpenAI Realtime session error ({exc}); reconnecting",
                        file=sys.stderr,
                        flush=True,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(RECONNECT_MAX_SEC, backoff * 2.0)
            finally:
                try:
                    await ws.close()
                except Exception:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        if display_line_open:
            print(flush=True)
            _emit(("eos",))
        if close_writer and writer is not None:
            writer.close()
    return switch_to_engine
