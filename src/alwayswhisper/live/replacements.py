"""User-configurable word replacements for live captions; stdlib-only.

Speech recognition sometimes writes a product name or a person's name as a
sound-alike word. A replacements file lists literal ``heard => written``
rules that are applied to every engine's text before it is shown or saved.

File format (UTF-8, one rule per line)::

    # comments and blank lines are ignored
    sound-alike => CorrectName
    re:pattern => CorrectName      # a regular expression instead of a literal

The file is read from ``--replacements PATH``, else the
``ALWAYSWHISPER_REPLACEMENTS`` environment variable, else
``~/.config/alwayswhisper/replacements.txt``. With no file there are no
replacements.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

REPLACEMENTS_ENV = "ALWAYSWHISPER_REPLACEMENTS"
DEFAULT_PATH = Path.home() / ".config/alwayswhisper/replacements.txt"
_SEPARATORS = ("=>", "->", "→")


def default_path():
    env = os.environ.get(REPLACEMENTS_ENV, "").strip()
    return Path(env).expanduser() if env else DEFAULT_PATH


def parse_rules(text):
    """Return [(compiled pattern, replacement)] from file text."""
    rules = []
    for number, line in enumerate((text or "").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sep in _SEPARATORS:
            if sep in line:
                left, _, right = line.partition(sep)
                break
        else:
            print(f"[replacements] line {number}: expected 'heard => written'; skipped",
                  file=sys.stderr, flush=True)
            continue
        left, right = left.strip(), right.strip()
        if not left:
            continue
        try:
            pattern = re.compile(left[3:] if left.startswith("re:") else re.escape(left))
        except re.error as exc:
            print(f"[replacements] line {number}: invalid pattern ({exc}); skipped",
                  file=sys.stderr, flush=True)
            continue
        rules.append((pattern, right))
    return rules


def load_rules(path=None):
    """Rules from `path` (default: env / ~/.config/alwayswhisper/replacements.txt).

    A missing or unreadable file means no replacements, never an error.
    """
    target = Path(path).expanduser() if path else default_path()
    try:
        return parse_rules(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return []


def apply_rules(text, rules):
    """Apply `rules` in order. A single ASCII space is kept or inserted
    between the replacement and an adjacent Latin letter or digit
    ("heardAI" -> "CorrectName AI")."""
    if not text or not isinstance(text, str) or not rules:
        return text
    for pattern, replacement in rules:
        source = text

        def repl(m, source=source, replacement=replacement):
            out = replacement
            start, end = m.start(), m.end()
            if not out:
                return out
            if (start > 0 and source[start - 1].isascii() and source[start - 1].isalnum()
                    and out[0].isascii() and out[0].isalnum()):
                out = " " + out
            if (end < len(source) and source[end].isascii() and source[end].isalnum()
                    and out[-1].isascii() and out[-1].isalnum()):
                out = out + " "
            return out

        text = pattern.sub(repl, text)
    return text
