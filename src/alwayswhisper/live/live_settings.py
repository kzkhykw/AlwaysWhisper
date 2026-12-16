"""Persisted live caption settings; stdlib-only (no AppKit or audio dependencies)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile


DEFAULT_PATH = Path.home() / ".config/alwayswhisper/live_settings.json"
TRANSCRIBE_ENGINES = ("whisper", "whisper-api", "cohere")
ENGINE_LABELS = {
    "whisper": "ローカル Whisper（mlx-whisper）",
    "whisper-api": "OpenAI Whisper API（逐次表示・gpt-realtime-whisper）",
    "cohere": "ローカル Cohere Transcribe 2",
}


def validate_engine(engine):
    if not isinstance(engine, str) or engine not in TRANSCRIBE_ENGINES:
        raise ValueError("音声認識エンジンの形式が不正です")
    return engine


@dataclass
class LiveSettings:
    transcribe_engine: str = "whisper"

    def as_dict(self):
        return {"transcribe_engine": self.transcribe_engine}


def load_settings(path=DEFAULT_PATH) -> LiveSettings:
    result = LiveSettings()
    if path is None:
        return result
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return result
    except (OSError, ValueError):
        return result
    if "transcribe_engine" in data:
        try:
            result.transcribe_engine = validate_engine(data["transcribe_engine"])
        except (ValueError, TypeError):
            pass
    return result


def save_settings(settings: LiveSettings, path=DEFAULT_PATH) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = stream.name
            json.dump(settings.as_dict(), stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
