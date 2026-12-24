"""Checks every training row passes: cleaned like production, labels exactly on the model's words, no test text or test value in it."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import sys
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.text_utils import detect_format, normalize_encoding, normalize_whitespace, strip_html, strip_markdown  # noqa: E402


class SpanAlignmentError(ValueError):
    """A label does not start and end on the model's word boundaries, or overlaps another label."""


# ---------- cleaning ----------
def production_clean(text: str) -> str:
    """The same steps as pipeline/preprocessor.py, so the model trains on the text it will see."""
    text = normalize_encoding(text)
    if detect_format(text) == "plain":
        text = strip_markdown(strip_html(text))
    return normalize_whitespace(text)


def clean_row(text: str, spans: list[tuple[int, int, str]]) -> tuple[str, list[tuple[int, int, str]]] | None:
    """Cleaned text with the labels moved to their new places; None when a labelled value itself would change."""
    new = production_clean(text)
    if new == text:
        return text, list(spans)
    where: list[int | None] = [None] * len(text)             # old index -> new index (None: removed or rewritten)
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, text, new, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                where[i1 + k] = j1 + k
    out = []
    for s, e, label in spans:
        kept = [where[k] for k in range(s, e) if where[k] is not None]
        if not kept or new[kept[0]:kept[-1] + 1] != normalize_encoding(text[s:e]):
            return None
        out.append((kept[0], kept[-1] + 1, label))
    return new, out


# ---------- the model's format ----------
@lru_cache(maxsize=1)
def _splitter():
    from gliner.data_processing.tokenizer import WordsSplitter      # the splitter GLiNER uses when it runs
    return WordsSplitter("whitespace")


def to_gliner(text: str, spans: list[tuple[int, int, str]]) -> dict:
    """Character labels [(start, end, label)] -> GLiNER training record. Raises SpanAlignmentError, never guesses."""
    toks = list(_splitter()(text))
    by_start = {s: i for i, (_, s, _) in enumerate(toks)}
    by_end = {e: i for i, (_, _, e) in enumerate(toks)}
    ner, prev_end = [], -1
    for s, e, label in sorted(spans):
        if s not in by_start or e not in by_end or by_start[s] > by_end[e]:
            raise SpanAlignmentError(f"{text[s:e]!r} ({label}) does not start and end on whole words")
        if s < prev_end:
            raise SpanAlignmentError(f"{text[s:e]!r} ({label}) overlaps the previous value")
        ner.append([by_start[s], by_end[e], label])
        prev_end = e
    return {"tokenized_text": [w for w, _, _ in toks], "ner": ner}


def pick_negatives(positives: list[str], labels: list[str], same: list[list[str]], rng: random.Random, max_k: int, max_total: int, fill: bool = False) -> list[str]:
    """Labels to teach the model are NOT in this row: up to one per label that is in it, or up to max_k in a row without private data;
    with `fill` as many as the model takes, for rows where every private value has a label: the service asks for all kinds at once.
    Never a label from a `same` group of one that is in the row (a full name is also a first and a last name)."""
    pos = set(positives)
    cap = max(0, max_total - len(pos)) if fill else max(0, min(max_k, max_total - len(pos)))
    blocked = pos | {x for group in same if pos & set(group) for x in group}
    pool = sorted(set(labels) - blocked)
    k = cap if fill else rng.randint(0, len(pos)) if pos else rng.randint(1, max(1, cap))
    return rng.sample(pool, min(k, cap, len(pool)))


# ---------- test data stays out ----------
_WORD = re.compile(r"[a-z0-9']+")


def _ngrams(text: str, n: int) -> set[str]:
    w = _WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def held_out(value: str, fraction: float) -> bool:
    """True for a fixed share of values (stable hash of the lower-cased value)."""
    return int(hashlib.sha256(("holdout:" + value.strip().lower()).encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12) < fraction


class Guard:
    """Refuses rows that copy test data. tests: [(id, text, [private values])]. O(len(row)) per row."""

    def __init__(self, tests, ngram: int, max_shared: int, min_value_chars: int, value_max_test_rows: int):
        """A value in more than value_max_test_rows test rows is vocabulary ("Christian", "high school"), not an identifier that can leak."""
        self.n, self.max_shared, self.min_value = ngram, max_shared, min_value_chars
        self._texts, self._grams, rows_with = set(), set(), {}
        for _id, text, values in tests:
            self._texts.add(" ".join(text.lower().split()))
            self._grams |= _ngrams(text, ngram)
            for v in {v.lower() for v in values if len(v) >= min_value_chars}:
                rows_with[v] = rows_with.get(v, 0) + 1
        self._values = {v for v, n in rows_with.items() if n <= value_max_test_rows}

    def reason(self, text: str, values: list[str]) -> str | None:
        if " ".join(text.lower().split()) in self._texts:
            return "equals a test text"
        shared = len(_ngrams(text, self.n) & self._grams)
        if shared > self.max_shared:
            return f"shares {shared} {self.n}-word phrases with a test row"
        for v in values:
            if len(v) >= self.min_value and v.lower() in self._values:
                return f"value {v!r} appears in a test set"
        return None


def load_tests(paths: list[str]) -> list[tuple[str, str, list[str]]]:
    """All test sets. One that is missing stops the build: without it, test text could end up in the training data."""
    tests = []
    for raw in paths:
        full = os.path.expanduser(os.path.expandvars(raw))
        if "$" in full:
            raise SystemExit(f"test set {raw}: set that environment variable first (the folder with the sealed test set)")
        p = ROOT / full                                       # an absolute path replaces ROOT
        if not p.is_file():
            raise SystemExit(f"test set not found: {p}")
        if p.suffix == ".csv":
            with p.open(encoding="utf-8", newline="") as f:
                tests += [(r["Example ID"], r["Original Query"], []) for r in csv.DictReader(f)]
        else:
            rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
            tests += [(r["id"], r["text"], [s["text"] for s in r["spans"]]) for r in rows]
    return tests
