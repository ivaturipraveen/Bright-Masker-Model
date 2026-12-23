"""Training text goes through the same reading step the service applies before the model sees it (masker/text.py), and the spans move with it.
A span whose value does not survive unchanged makes the row rejected: it is never kept with a wrong label."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from masker.text import read  # noqa: E402

INVISIBLE = "\r\x00\u200b\u00ad"


def production_clean(text: str) -> str:
    return read(text).text


def clean_row(text: str, spans: list[tuple[int, int, str]]) -> tuple[str, list[tuple[int, int, str]]] | None:
    r = read(text)
    out = []
    for s, e, label in spans:
        inside = [k for k in range(len(r.text)) if r.starts[k] >= s and r.ends[k] <= e]
        covered = {i for k in inside for i in range(r.starts[k], r.ends[k])}
        removed = "".join(text[i] for i in range(s, e) if i not in covered)
        if not inside or removed.strip(INVISIBLE) or re.search(r"[ \t]{2}", text[s:e]):
            return None
        out.append((inside[0], inside[-1] + 1, label))
    return r.text, out
