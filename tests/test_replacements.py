"""User-configurable live caption replacements."""
from alwayswhisper.live import replacements as rp


def test_parse_rules_literals_regex_and_comments(capsys):
    rules = rp.parse_rules("# c\n\nfoo => Bar\nbaz -> Qux\nre:a+b => X\nno separator\n")
    assert [r for _, r in rules] == ["Bar", "Qux", "X"]
    assert "expected" in capsys.readouterr().err


def test_literal_rules_are_escaped_and_regex_rules_match():
    rules = rp.parse_rules("a.b => Z\nre:x\\d+ => N")
    assert rp.apply_rules("a.b axb x42", rules) == "Z axb N"


def test_spacing_next_to_latin():
    rules = rp.parse_rules("みそ => Mishearing")
    assert rp.apply_rules("みそAI", rules) == "Mishearing AI"
    assert rp.apply_rules("AIみそ", rules) == "AI Mishearing"
    assert rp.apply_rules("みそのページ", rules) == "Mishearingのページ"


def test_missing_file_means_no_replacements(tmp_path, monkeypatch):
    monkeypatch.delenv(rp.REPLACEMENTS_ENV, raising=False)
    assert rp.load_rules(tmp_path / "missing.txt") == []
    monkeypatch.setenv(rp.REPLACEMENTS_ENV, str(tmp_path / "missing.txt"))
    assert rp.load_rules() == []
    assert rp.apply_rules("そのまま", []) == "そのまま"


def test_env_file_is_loaded(tmp_path, monkeypatch):
    f = tmp_path / "r.txt"
    f.write_text("みそ => Name\n", encoding="utf-8")
    monkeypatch.setenv(rp.REPLACEMENTS_ENV, str(f))
    assert rp.apply_rules("みそ", rp.load_rules()) == "Name"


def test_invalid_regex_is_skipped(capsys):
    assert rp.parse_rules("re:( => X\nok => Y\n") == rp.parse_rules("ok => Y\n")
    assert "invalid pattern" in capsys.readouterr().err
