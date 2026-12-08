"""Core pieces of the train_v2 builder: tokenization identical to inference, template rendering with exact
character offsets, and the contamination guard. No policy here: all numbers come from config/train_v2.yaml."""
from __future__ import annotations

import re
import string
from functools import lru_cache


class SpanAlignmentError(ValueError):
    """A span does not start and end on token boundaries of the inference splitter, or overlaps another span."""


@lru_cache(maxsize=1)
def _splitter():
    # The very splitter GLiNER uses at inference (gliner_config.json: words_splitter_type = whitespace).
    from gliner.data_processing.tokenizer import WordsSplitter
    return WordsSplitter("whitespace")


def tokenize(text: str) -> list[tuple[str, int, int]]:
    return list(_splitter()(text))


def to_gliner(text: str, spans: list[tuple[int, int, str]]) -> dict:
    """Character spans [(start, end, label)] -> GLiNER training record. Raises SpanAlignmentError, never guesses."""
    toks = tokenize(text)
    by_start = {s: i for i, (_, s, _) in enumerate(toks)}
    by_end = {e: i for i, (_, _, e) in enumerate(toks)}
    ner, prev_end = [], -1
    for s, e, label in sorted(spans):
        if s not in by_start or e not in by_end or by_start[s] > by_end[e]:
            raise SpanAlignmentError(f"span {s}:{e} ({text[s:e]!r}) is not on token boundaries")
        if s < prev_end:
            raise SpanAlignmentError(f"span {s}:{e} overlaps the previous span")
        ner.append([by_start[s], by_end[e], label])
        prev_end = e
    return {"tokenized_text": [w for w, _, _ in toks], "ner": ner}


def render(template: str, **values: tuple[str, str | None]) -> tuple[str, list[tuple[int, int, str]]]:
    """Fill a str.format-style template. values: field -> (text, label); label None = untagged filler.
    Returns the text and the character spans of the tagged values (exact by construction)."""
    out: list[str] = []
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for literal, field, _spec, _conv in string.Formatter().parse(template):
        out.append(literal)
        pos += len(literal)
        if field is None:
            continue
        text, label = values[field]            # KeyError on a missing field: the caller counts it, nothing is swallowed here
        if label is not None and text:
            spans.append((pos, pos + len(text), label))
        out.append(text)
        pos += len(text)
    return "".join(out), spans


_WORD = re.compile(r"[a-z0-9']+")


def _ngrams(text: str, n: int) -> set[str]:
    w = _WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


class Guard:
    """Rejects training rows that copy test data (CLAUDE.md: never tune on test data).
    tests: iterable of (id, text, [pii values]). Runs in O(len(row)) per row after an O(total test text) build."""

    def __init__(self, tests, ngram: int, max_shared: int, min_value_chars: int):
        self.n, self.max_shared, self.min_value = ngram, max_shared, min_value_chars
        self._grams: set[str] = set()
        self._values: set[str] = set()
        for _id, text, values in tests:
            self._grams |= _ngrams(text, ngram)
            self._values |= {v.lower() for v in values if len(v) >= min_value_chars}

    def reason(self, text: str, values: list[str]) -> str | None:
        shared = len(_ngrams(text, self.n) & self._grams)
        if shared > self.max_shared:
            return f"shares {shared} {self.n}-grams with a test row"
        for v in values:
            if len(v) >= self.min_value and v.lower() in self._values:
                return f"value {v!r} appears in a test set"
        return None
