"""Tests for OpenAI Realtime API streaming transcription in alwayswhisper.live."""
from __future__ import annotations

import asyncio
import base64
from contextlib import nullcontext
import json
import queue
import sys
import types

import numpy as np
import pytest

from alwayswhisper.cli import build_parser
from alwayswhisper.live import (
    caption_overlay as co,
    cli,
    live_input as li,
    live_settings as ls,
    live_transcriber as lt,
    openai_realtime_transcriber as rt,
)


class FakeWebSocket:
    """In-memory async WebSocket for deterministic protocol testing."""

    def __init__(self, script=None, *, on_send=None):
        self.sent: list[dict] = []
        self._incoming: asyncio.Queue = asyncio.Queue()
        self._on_send = on_send
        self.closed = False
        for ev in (script or []):
            self._incoming.put_nowait(json.dumps(ev, ensure_ascii=False))

    def push_server_event(self, event: dict) -> None:
        self._incoming.put_nowait(json.dumps(event, ensure_ascii=False))

    async def send(self, raw: str) -> None:
        payload = json.loads(raw)
        self.sent.append(payload)
        if self._on_send is not None:
            self._on_send(payload, self)

    async def close(self) -> None:
        self.closed = True
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


def _tone(sr: int, duration_s: float, amp: float = 0.2) -> np.ndarray:
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _silence(sr: int, duration_s: float) -> np.ndarray:
    return np.zeros(int(round(sr * duration_s)), dtype=np.float32)


def test_resolve_api_key_prefers_env_then_dotenv(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nexport OPENAI_API_KEY='sk-from-dotenv'\n", encoding="utf-8")
    assert rt.resolve_api_key(env={"OPENAI_API_KEY": " sk-from-env "}, env_file=str(env_file)) == "sk-from-env"
    assert rt.resolve_api_key(env={}, env_file=str(env_file)) == "sk-from-dotenv"
    assert rt.resolve_api_key(env={}, env_file=str(tmp_path / "missing.env")) is None


def test_resample_and_pcm16_roundtrip():
    out = rt.resample_to_24k(_tone(48000, 0.1, amp=0.5), 48000)
    assert out.dtype == np.float32 and len(out) == 2400
    b64 = rt.float32_to_pcm16_b64(np.array([-1.5, -1.0, 0.0, 1.0, 1.5], dtype=np.float32))
    decoded = np.frombuffer(base64.b64decode(b64), dtype="<i2")
    assert list(decoded) == [-32767, -32767, 0, 32767, 32767]


def test_build_session_update_variants():
    p1 = rt.build_session_update(
        model="gpt-realtime-whisper", language="ja-en", prompt="Notion", delay="minimal"
    )
    in1 = p1["session"]["audio"]["input"]
    assert p1["session"]["type"] == "transcription"
    assert in1["format"] == {"type": "audio/pcm", "rate": 24000}
    assert in1["turn_detection"] is None
    assert in1["transcription"] == {"model": "gpt-realtime-whisper", "language": "ja", "delay": "minimal"}
    assert "prompt" not in in1["transcription"]

    p2 = rt.build_session_update(
        model="gpt-4o-transcribe", language="en-ja", prompt="Notion", silence_sec=0.5
    )
    in2 = p2["session"]["audio"]["input"]
    assert in2["noise_reduction"] == {"type": "near_field"}
    assert in2["transcription"] == {"model": "gpt-4o-transcribe", "language": "en", "prompt": "Notion"}
    assert in2["turn_detection"]["type"] == "server_vad"
    assert in2["turn_detection"]["silence_duration_ms"] == 500

    p3 = rt.build_session_update(model="gpt-realtime-whisper", language="auto")
    assert "language" not in p3["session"]["audio"]["input"]["transcription"]
    with pytest.raises(ValueError):
        rt.validate_delay("invalid")


def test_streaming_speech_gate_streams_immediately_and_commits_on_silence():
    sr = 16000
    gate = rt.StreamingSpeechGate(sr, silence_sec=0.3, min_speech_sec=0.2, max_sec=5.0, pre_roll_sec=0.2, gate=0.01)
    assert gate.push(_silence(sr, 0.1), wall=1000.1) == []
    a1 = gate.push(_tone(sr, 0.15, amp=0.2), wall=1000.25)
    assert [a.kind for a in a1] == ["append"] and gate.active is True
    a2 = gate.push(_tone(sr, 0.15, amp=0.2), wall=1000.40)
    assert [a.kind for a in a2] == ["append"]
    a3 = gate.push(_silence(sr, 0.35), wall=1000.75)
    assert [a.kind for a in a3] == ["append", "commit"]
    assert gate.active is False


def test_streaming_speech_gate_clears_transient_click():
    sr = 16000
    gate = rt.StreamingSpeechGate(sr, silence_sec=0.2, min_speech_sec=0.2, max_sec=5.0, pre_roll_sec=0.1, gate=0.01)
    assert [a.kind for a in gate.push(_tone(sr, 0.05, amp=0.2))] == ["append"]
    assert [a.kind for a in gate.push(_silence(sr, 0.25))] == ["append", "clear"]


def test_realtime_worker_streams_deltas_updates_overlay_and_writes_transcript(tmp_path, capsys):
    sr = 16000
    jsonl_path = tmp_path / "live.jsonl"
    md_path = tmp_path / "2026-12-01.md"
    writer = lt.TranscriptWriter(
        str(jsonl_path),
        str(md_path),
        {
            "started_at": "2026-12-01T19:00:00+09:00",
            "samplerate": sr,
            "model": "gpt-realtime-whisper",
            "language": "ja",
            "prompt": None,
            "date_str": "2026-12-01",
            "session_hms": "19:00:00",
        },
    )
    display_q: queue.Queue = queue.Queue()
    audio_q: queue.Queue = queue.Queue()
    ws_holder: list[FakeWebSocket] = []

    def on_send(payload: dict, ws: FakeWebSocket):
        if payload["type"] == "session.update":
            ws.push_server_event({"type": "session.updated"})
        elif payload["type"] == "input_audio_buffer.commit":
            ws.push_server_event({"type": "input_audio_buffer.committed", "item_id": "item_1"})
            ws.push_server_event(
                {"type": "conversation.item.input_audio_transcription.delta", "item_id": "item_1", "delta": "今日は"}
            )
            ws.push_server_event(
                {"type": "conversation.item.input_audio_transcription.delta", "item_id": "item_1", "delta": "晴れです"}
            )
            ws.push_server_event(
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "item_1", "transcript": "今日は晴れです。"}
            )

    async def fake_connect(api_key: str, url: str):
        ws = FakeWebSocket(on_send=on_send)
        ws_holder.append(ws)
        return ws

    audio_q.put((_tone(sr, 0.3, amp=0.2), 1796119200.0))
    audio_q.put((_silence(sr, 0.45), 1796119200.45))
    audio_q.put(None)

    cfg = {
        "sr": sr,
        "model": "gpt-realtime-whisper",
        "language": "ja",
        "engine": "whisper-api",
        "display_mode": "word",
        "api_delay": "minimal",
        "api_key": "sk-test",
        "silence_sec": 0.4,
        "min_speech_sec": 0.2,
        "max_sec": 8.0,
        "pre_roll_sec": 0.2,
        "gate": 0.01,
        "async_caption_translation": False,
    }
    rt.run_realtime_worker(
        audio_q,
        cfg,
        display_q=display_q,
        writer=writer,
        emit_display=lt._emit_display,
        clean_text_fn=lambda raw: lt.clean_transcription({"text": raw}),
        translate_fn=lt._translated_display_text,
        ws_connect=fake_connect,
    )

    events = []
    while not display_q.empty():
        events.append(display_q.get_nowait())

    assert events == [
        ("chunk", "今日は", 1),
        ("chunk", "晴れです", 1),
        ("replace", "今日は晴れです。", 1),
        ("eos",),
    ]

    model = co.CaptionLineModel(idle_clear_sec=5.0)
    for idx, ev in enumerate(events):
        model.apply(ev, 10.0 + idx * 0.1)
    assert model._text == "今日は晴れです。" and model._history == [] and model._ended is True
    assert "今日は晴れです。" in md_path.read_text(encoding="utf-8")
    assert "今日は晴れです" in capsys.readouterr().out


def test_worker_live_switches_between_local_and_whisper_api(tmp_path, monkeypatch):
    sr = 16000
    jsonl_path = tmp_path / "live.jsonl"
    md_path = tmp_path / "2026-12-01.md"
    display_q: queue.Queue = queue.Queue()
    audio_q: queue.Queue = queue.Queue()
    engine_state = types.SimpleNamespace(value=0)

    def fake_make_transcribe_fn(cfg):
        return (lambda audio16k: {"text": "ローカル発話", "segments": [{"start": 0.0, "end": 0.3, "text": "ローカル発話"}]}), "whisper"

    monkeypatch.setattr(lt, "_make_transcribe_fn", fake_make_transcribe_fn)

    def on_send(payload: dict, ws: FakeWebSocket):
        if payload["type"] == "session.update":
            ws.push_server_event({"type": "session.updated"})
        elif payload["type"] == "input_audio_buffer.commit":
            ws.push_server_event({"type": "input_audio_buffer.committed", "item_id": "rt_1"})
            ws.push_server_event(
                {"type": "conversation.item.input_audio_transcription.delta", "item_id": "rt_1", "delta": "API逐次"}
            )
            ws.push_server_event(
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "rt_1", "transcript": "API逐次発話"}
            )

    async def fake_connect(api_key: str, url: str):
        return FakeWebSocket(on_send=on_send)

    monkeypatch.setattr(rt, "_default_ws_connect", fake_connect)

    audio_q.put((_tone(sr, 0.3, amp=0.2), 1796119200.0))
    audio_q.put((_silence(sr, 0.45), 1796119200.45))
    audio_q.put(("set_engine", "whisper-api"))
    audio_q.put((_tone(sr, 0.3, amp=0.2), 1796119202.0))
    audio_q.put((_silence(sr, 0.45), 1796119202.45))
    audio_q.put(("set_engine", "whisper"))
    audio_q.put(None)

    cfg = {
        "sr": sr,
        "model": "mlx-community/whisper-large-v3-mlx",
        "language": "ja",
        "engine": "whisper",
        "display_mode": "word",
        "api_delay": "low",
        "api_key": "sk-test",
        "jsonl_path": str(jsonl_path),
        "md_path": str(md_path),
        "meta": {
            "started_at": "2026-12-01T19:00:00+09:00",
            "samplerate": sr,
            "model": "mlx-community/whisper-large-v3-mlx",
            "language": "ja",
            "prompt": None,
            "date_str": "2026-12-01",
            "session_hms": "19:00:00",
        },
        "silence_sec": 0.4,
        "min_speech_sec": 0.2,
        "max_sec": 8.0,
        "pre_roll_sec": 0.2,
        "gate": 0.01,
        "async_caption_translation": False,
    }
    lt._worker(audio_q, cfg, display_q, None, engine_state)

    events = []
    while not display_q.empty():
        events.append(display_q.get_nowait())

    assert ("engine", "whisper-api") in events
    assert ("engine", "whisper") in events
    assert ("chunk", "API逐次", 1) in events
    assert ("replace", "API逐次発話", 1) in events
    assert engine_state.value == lt.SWITCHABLE_ENGINES.index("whisper") + 1
    md_text = md_path.read_text(encoding="utf-8")
    assert "ローカル発話" in md_text and "API逐次発話" in md_text


def test_cli_whisper_api_skips_arm64_and_mlx_requirement(monkeypatch, tmp_path):
    from alwayswhisper.live import transcript_settings

    monkeypatch.setattr(transcript_settings, "SETTINGS_PATH", tmp_path / "local.json")
    monkeypatch.setattr(ls, "load_settings", lambda *a, **kw: ls.LiveSettings())
    monkeypatch.setattr(rt, "resolve_api_key", lambda *a, **kw: "sk-ok")
    monkeypatch.setattr(cli, "sys", types.SimpleNamespace(platform="darwin", stderr=sys.stderr))
    monkeypatch.setattr(cli, "platform", types.SimpleNamespace(machine=lambda: "x86_64"))
    monkeypatch.setattr(
        cli,
        "importlib",
        types.SimpleNamespace(util=types.SimpleNamespace(find_spec=lambda name: object() if name == "websockets" else None)),
    )
    monkeypatch.setattr(cli, "session_lock", nullcontext)
    monkeypatch.setattr(co, "_require_appkit", lambda: None)

    captured = {}

    class DummyTranscriber:
        def __init__(self, sr, model, language, directory, **kwargs):
            captured["model"] = model
            captured["kwargs"] = kwargs
        def start(self):
            captured["started"] = True
        def feed(self, chunk):
            pass
        def get_audio_level(self):
            return None
        def set_language(self, lang):
            return True
        def get_language(self):
            return "ja"
        def set_engine(self, eng):
            return True
        def get_engine(self):
            return "whisper-api"
        def stop(self):
            return {"jsonl_path": "s.jsonl"}

    class DummyStream:
        def __init__(self, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_overlay(display_queue, **kwargs):
        captured["overlay_engine"] = kwargs["engine"]
        raise KeyboardInterrupt

    monkeypatch.setattr(lt, "LiveTranscriber", DummyTranscriber)
    monkeypatch.setattr(co, "run_console_overlay", fake_overlay)
    monkeypatch.setattr(cli.multiprocessing, "get_context", lambda _: types.SimpleNamespace(Queue=lambda **kw: types.SimpleNamespace(close=lambda: None)))
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        types.SimpleNamespace(query_devices=lambda *a: {"name": "Mic", "default_samplerate": 48000}, InputStream=DummyStream),
    )

    args = build_parser().parse_args(
        ["live", "--engine", "whisper-api", "--api-delay", "minimal", "--ui-language", "ja", "--transcript-dir", str(tmp_path)]
    )
    cli.run(args)
    assert captured["started"] is True
    assert captured["model"] == "gpt-realtime-whisper"
    assert captured["kwargs"]["engine"] == "whisper-api"
    assert captured["kwargs"]["api_delay"] == "minimal"
    assert captured["overlay_engine"] == "whisper-api"
