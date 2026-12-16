"""Cohere Transcribe 2 live engine: result mapping, trailing 。 and engine wiring (no model load)."""
import json
import queue
import sys
import types

import numpy as np
import pytest

from alwayswhisper.live import live_settings as ls
from alwayswhisper.live import live_transcriber as lt


JA_TEXT = "使うこともできるんですね。このようにスキルっていうのを"
JA_CHUNKS = [
    {"text": w, "timestamp": (0.3 + i * 0.2, 0.45 + i * 0.2)}
    for i, w in enumerate(["使", "う", "こと", "も", "できる", "んですね", "この", "ように",
                           "ス", "キ", "ル", "っていう", "の", "を"])
]
EN_TEXT = "The quick brown fox jumps over the lazy dog. Tomorrow morning, I will."
EN_CHUNKS = [
    {"text": w, "timestamp": (i * 0.3, i * 0.3 + 0.25)}
    for i, w in enumerate(["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy",
                           "dog.", "Tomorrow", "morning,", "I", "will."])
]


def _squash(s):
    return "".join(s.split())


def _tone(n, sr=16000, freq=300.0, amp=0.2):
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _noise(n, amp=0.001, seed=42):
    return (amp * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


def test_japanese_punctuation_is_attached_and_words_rebuild_text():
    result = lt.cohere_result_to_whisper(JA_TEXT, JA_CHUNKS, 4.0)
    words = lt.extract_timed_words(result)
    assert "んですね。" in [w for w, _, _ in words]
    assert _squash("".join(w for w, _, _ in words)) == _squash(JA_TEXT)
    assert lt.clean_transcription(result) == JA_TEXT
    units = lt.display_units(lt.clean_segments(result), lt.clean_transcription(result))
    assert len(units) == len(JA_CHUNKS)
    assert "".join(u for u, _, _ in units) == JA_TEXT


def test_english_words_keep_spaces_and_rebuild_text():
    result = lt.cohere_result_to_whisper(EN_TEXT, EN_CHUNKS, 5.0)
    units = lt.display_units(lt.clean_segments(result), lt.clean_transcription(result))
    assert "".join(u for u, _, _ in units) == EN_TEXT
    assert units[1][0] == " quick"
    assert units[8][0] == " dog."


def test_timestamps_are_monotonic_and_segment_spans_words():
    result = lt.cohere_result_to_whisper(JA_TEXT, JA_CHUNKS, 4.0)
    words = lt.extract_timed_words(result)
    starts = [s for _, s, _ in words]
    assert starts == sorted(starts)
    seg = result["segments"][0]
    assert seg["start"] == words[0][1]
    assert seg["end"] == words[-1][2]


def test_empty_text_gives_no_segments_and_is_dropped():
    result = lt.cohere_result_to_whisper("", [], 3.0)
    assert result["segments"] == []
    assert lt.clean_transcription(result) == ""


def test_unlocatable_chunk_falls_back_to_raw_words():
    chunks = [{"text": "存在しない", "timestamp": (0.0, 0.5)}]
    words = lt.cohere_display_words("まったく別の文", chunks)
    assert words == [{"word": "存在しない", "start": 0.0, "end": 0.5}]


def test_whisper_only_signals_absent_do_not_drop_text():
    result = lt.cohere_result_to_whisper(JA_TEXT, JA_CHUNKS, 4.0)
    seg = result["segments"][0]
    assert "no_speech_prob" not in seg and "avg_logprob" not in seg
    assert lt.clean_transcription(result, no_speech_max=0.0, logprob_min=0.0) == JA_TEXT


def test_repetition_loop_still_dropped():
    text = "サイト、サイト、サイト、サイト、サイト、サイト"
    result = lt.cohere_result_to_whisper(text, [], 3.0)
    assert lt.clean_transcription(result) == ""


def test_model_for_local_engine_switch():
    assert lt._model_for_local_engine("whisper", "mlx-community/whisper-large-v3-mlx", "whisper") == \
        "mlx-community/whisper-large-v3-mlx"
    assert lt._model_for_local_engine("cohere", "mlx-community/whisper-large-v3-mlx", "whisper") == \
        lt.COHERE_DEFAULT_MODEL
    assert lt._model_for_local_engine("whisper", lt.COHERE_DEFAULT_MODEL, "cohere") == \
        lt._WHISPER_FALLBACK_MODEL
    assert "cohere" in lt.SWITCHABLE_ENGINES
    assert ls.validate_engine("cohere") == "cohere"
    assert ls.ENGINE_LABELS["cohere"] == "ローカル Cohere Transcribe 2"
    assert ls.LiveSettings().transcribe_engine == "whisper"


def test_cohere_load_failure_falls_back_to_whisper(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "transformers", None)
    fake = types.ModuleType("mlx_whisper")
    fake.transcribe = lambda *a, **k: {"text": "x", "segments": []}
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
    fn, engine = lt._make_transcribe_fn({"engine": "cohere", "model": lt.COHERE_DEFAULT_MODEL,
                                         "language": "ja", "display_mode": "word"})
    assert engine == "whisper"
    assert "cohere engine unavailable" in capsys.readouterr().out


def _ja_chunks(text_words):
    return [{"text": w, "timestamp": (0.2 * i, 0.2 * i + 0.15)} for i, w in enumerate(text_words)]


def test_trailing_kuten_removed_from_japanese_cohere_text_and_words():
    text = "なぜかすべての文章の最後に句点が入ってしまうので直してほしい。"
    chunks = _ja_chunks(["なぜか", "すべて", "の", "文章", "の", "最後", "に", "句点", "が",
                         "入って", "しまう", "ので", "直し", "て", "ほしい"])
    result = lt.cohere_result_to_whisper(text, chunks, 4.0, "ja")
    want = text[:-1]
    assert result["text"] == want
    assert lt.clean_transcription(result) == want
    units = lt.display_units(lt.clean_segments(result), lt.clean_transcription(result))
    assert "".join(u for u, _, _ in units) == want
    assert len(units) == len(chunks)


def test_trailing_kuten_keeps_questions_exclamations_and_inner_periods():
    assert lt.cohere_result_to_whisper("あれ、変わってるっけ?", [], 2.0, "ja")["text"] == "あれ、変わってるっけ?"
    assert lt.cohere_result_to_whisper("すごい！", [], 2.0, "ja")["text"] == "すごい！"
    assert lt.cohere_result_to_whisper("本当に？。", [], 2.0, "ja")["text"] == "本当に？"
    inner = "使うこともできるんですね。このようにスキルっていうのを"
    assert lt.cohere_result_to_whisper(inner, [], 2.0, "ja")["text"] == inner
    assert lt.cohere_result_to_whisper("これはテスト.", [], 2.0, "ja")["text"] == "これはテスト"


def test_english_cohere_text_keeps_final_period():
    result = lt.cohere_result_to_whisper(EN_TEXT, EN_CHUNKS, 5.0, "en")
    assert result["text"] == EN_TEXT


def _run_worker(tmp_path, monkeypatch, text, engine, replacements_file=None):
    result = {"text": text}
    monkeypatch.setattr(lt, "_make_transcribe_fn", lambda cfg: (lambda audio: result, engine))
    jsonl_path = tmp_path / "t.jsonl"
    md_path = tmp_path / "2026-07-28.md"
    meta = {"started_at": "2026-07-28T09:00:00+09:00", "date_str": "2026-07-28",
            "session_hms": "09:00:00", "model": "fake-model"}
    cfg = {"sr": 16000, "model": "fake-model", "language": "ja", "engine": engine,
           "jsonl_path": str(jsonl_path), "md_path": str(md_path), "meta": meta,
           "silence_sec": 0.8, "min_speech_sec": 0.3, "max_sec": 25.0, "pre_roll_sec": 0.3,
           "display_mode": "sentence"}
    if replacements_file is not None:
        cfg["replacements_file"] = str(replacements_file)
    q = queue.Queue()
    q.put(_tone(16000))
    q.put(_noise(16000))
    q.put(None)
    lt._worker(q, cfg)
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    return [r["text"] for r in records if "text" in r]


def test_worker_strips_trailing_kuten_for_cohere_only(tmp_path, monkeypatch):
    monkeypatch.setenv(lt.replacements.REPLACEMENTS_ENV, str(tmp_path / "none.txt"))
    assert _run_worker(tmp_path, monkeypatch, "更新されてもね。", "cohere") == ["更新されてもね"]
    other = tmp_path / "w"
    other.mkdir()
    assert _run_worker(other, monkeypatch, "更新されてもね。", "whisper") == ["更新されてもね。"]


def test_worker_applies_user_replacements(tmp_path, monkeypatch):
    rules = tmp_path / "replacements.txt"
    rules.write_text("# example\nみそひありんぐ => CorrectName\n", encoding="utf-8")
    assert _run_worker(tmp_path, monkeypatch, "みそひありんぐのページです。", "cohere",
                       replacements_file=rules) == ["CorrectNameのページです"]


def test_worker_without_replacements_file_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(lt.replacements.REPLACEMENTS_ENV, str(tmp_path / "missing.txt"))
    assert _run_worker(tmp_path, monkeypatch, "みそひありんぐのページです", "whisper") == \
        ["みそひありんぐのページです"]


def test_live_switch_between_whisper_and_cohere_loads_each_engine(tmp_path, monkeypatch):
    loaded = []

    def fake_make(cfg):
        loaded.append((cfg["engine"], cfg["model"]))
        return (lambda audio: {"text": ""}, cfg["engine"])

    monkeypatch.setattr(lt, "_make_transcribe_fn", fake_make)
    cfg = {"sr": 16000, "model": "mlx-community/whisper-large-v3-mlx", "language": "ja",
           "engine": "whisper", "jsonl_path": str(tmp_path / "t.jsonl"),
           "md_path": str(tmp_path / "d.md"),
           "meta": {"started_at": "2026-07-28T09:00:00+09:00", "date_str": "2026-07-28",
                    "session_hms": "09:00:00", "model": "m"},
           "silence_sec": 0.8, "min_speech_sec": 0.3, "max_sec": 25.0, "pre_roll_sec": 0.3}
    q = queue.Queue()
    q.put(("set_engine", "cohere"))
    q.put(("set_engine", "whisper"))
    q.put(("set_engine", "cohere"))
    q.put(None)
    lt._worker(q, cfg)
    # Each engine loads once; switching back reuses the cached decoder.
    assert loaded == [("whisper", "mlx-community/whisper-large-v3-mlx"),
                      ("cohere", lt.COHERE_DEFAULT_MODEL)]
