"""Tests for live caption settings persistence, overlay controller, and settings UI."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from alwayswhisper.cli import build_parser
from alwayswhisper.live import (
    caption_overlay as co,
    cli,
    live_settings as ls,
    openai_realtime_transcriber as rt,
)


class Renderer:
    def show(self, *args, **kwargs):
        return (0, 0, 300, 100), []

    def hide(self):
        pass


def test_live_settings_round_trip_and_fallback(tmp_path):
    path = tmp_path / "nested/live_settings.json"
    saved = ls.LiveSettings(transcribe_engine="whisper-api")
    ls.save_settings(saved, path)
    assert ls.load_settings(path) == saved
    assert list(path.parent.iterdir()) == [path]
    assert ls.load_settings(None) == ls.LiveSettings()

    path.write_text("{broken", encoding="utf-8")
    assert ls.load_settings(path) == ls.LiveSettings()
    path.write_text('{"transcribe_engine": "unknown"}', encoding="utf-8")
    assert ls.load_settings(path) == ls.LiveSettings()
    with pytest.raises(ValueError):
        ls.validate_engine("unknown")


def test_controller_engine_switch_persists_and_rolls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(co._OverlayController, "_mouse_location", lambda self: (-99999, -99999))
    requested = []
    worker_engine = ["whisper"]
    c = co._OverlayController(
        None,
        renderer=Renderer(),
        settings_path=None,
        preferences_path=tmp_path / "live_settings.json",
        position="dynamic-island",
        language="ja",
        engine="whisper",
        engine_change=lambda eng: requested.append(eng) or True,
        engine_source=lambda: worker_engine[0],
    )
    try:
        c.set_transcribe_engine("whisper-api")
        assert requested == ["whisper-api"]
        assert c._engine_pending == "whisper-api"
        assert c._engine == "whisper"
        assert ls.load_settings(c._preferences_path).transcribe_engine == "whisper-api"

        with pytest.raises(ValueError, match="切り替え完了"):
            c.set_transcribe_engine("whisper")

        # Worker acknowledges via engine_source during tick().
        worker_engine[0] = "whisper-api"
        c.tick(now=1.0)
        assert c._engine == "whisper-api"
        assert c._engine_pending is None

        # Persistence failure rolls back the switch.
        monkeypatch.setattr(ls, "save_settings", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            c.set_transcribe_engine("whisper")
        assert requested[-2:] == ["whisper", "whisper-api"]
        assert c._engine == "whisper-api"
        assert c._engine_pending is None
    finally:
        c.close()


def test_settings_window_change_engine_and_language():
    from alwayswhisper.live.live_settings_ui import LiveSettingsWindow

    switched_engine = []
    switched_lang = []
    messages = []
    engine_idx = [1]
    lang_idx = [1]

    w = LiveSettingsWindow.__new__(LiveSettingsWindow)
    w.engine = NS(
        indexOfSelectedItem=lambda: engine_idx[0],
        selectItemAtIndex_=lambda i: engine_idx.__setitem__(0, i),
        setEnabled_=lambda _v: None,
    )
    w.language = NS(
        indexOfSelectedItem=lambda: lang_idx[0],
        selectItemAtIndex_=lambda i: lang_idx.__setitem__(0, i),
        setEnabled_=lambda _v: None,
    )
    w.quit_button = NS(setEnabled_=lambda _v: None)
    w.message = lambda text, error=False: messages.append((str(text), error))
    w.owner = NS(
        _live_settings=ls.LiveSettings(transcribe_engine="whisper"),
        _engine="whisper",
        _engine_pending=None,
        _engine_change=lambda e: True,
        _language="ja",
        _language_pending=None,
        _language_change=lambda l: True,
        can_quit=True,
        set_transcribe_engine=lambda e: switched_engine.append(e),
        request_language=lambda l: switched_lang.append(l),
    )

    w.change_engine()
    assert switched_engine == ["whisper-api"]
    assert messages[-1][1] is False

    lang_idx[0] = 1  # user selects "en"
    w.change_language()
    assert switched_lang == ["en"]
    assert messages[-1][1] is False

    w.owner.set_transcribe_engine = lambda _e: (_ for _ in ()).throw(RuntimeError("OPENAI_API_KEY missing"))
    w.change_engine()
    assert messages[-1][1] is True
    assert "OPENAI_API_KEY" in messages[-1][0]


def test_cli_applies_saved_engine_unless_explicit_or_missing_prereqs(monkeypatch):
    monkeypatch.setattr(ls, "load_settings", lambda: ls.LiveSettings(transcribe_engine="whisper-api"))
    monkeypatch.setattr(rt, "resolve_api_key", lambda *a, **kw: "sk-ok")
    monkeypatch.setattr(
        cli,
        "importlib",
        NS(util=NS(find_spec=lambda name: object() if name == "websockets" else None)),
    )

    args_default = build_parser().parse_args(["live"])
    cli._apply_live_settings(args_default)
    assert args_default.engine == "whisper-api"

    args_explicit = build_parser().parse_args(["live", "--engine", "whisper"])
    cli._apply_live_settings(args_explicit)
    assert args_explicit.engine == "whisper"

    monkeypatch.setattr(rt, "resolve_api_key", lambda *a, **kw: None)
    args_fallback = build_parser().parse_args(["live"])
    cli._apply_live_settings(args_fallback)
    assert args_fallback.engine == "whisper"
