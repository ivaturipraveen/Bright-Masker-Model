"""Core pieces of the dataset builder: tokenization identical to inference, template rendering with exact
character offsets, and the contamination guard. No policy here: all numbers come from the recipe."""
from __future__ import annotations

import hashlib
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


def value_held_out(value: str, fraction: float) -> bool:
    """True for the share `fraction` of values kept out of training (stable hash of the lower-cased value): the unseen-value test draws from these."""
    h = int(hashlib.sha256(("holdout:" + value.strip().lower()).encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)
    return h < fraction


class Guard:
    """Rejects training rows that copy test data (never tune on test data).
    tests: iterable of (id, text, [pii values]). Runs in O(len(row)) per row after an O(total test text) build."""

    def __init__(self, tests, ngram: int, max_shared: int, min_value_chars: int, value_max_test_rows: int | None = None, ngram_tests=None):
        """value_max_test_rows: a value found in MORE test rows than this is vocabulary ("Christian", "high school"), not a leakable identifier, and is not
        blocked by the value rule (the n-gram rule still applies). None = block every value (the original behaviour).
        ngram_tests: rows whose text feeds the n-gram rule; default all of `tests`. (Test rows copied from Nemotron share its boilerplate with Nemotron train rows.)"""
        self.n, self.max_shared, self.min_value = ngram, max_shared, min_value_chars
        self._grams: set[str] = set()
        self._texts = {" ".join(t.lower().split()) for _id, t, _v in tests}      # a short row can equal a test text and still share no 6-gram
        rows_with: dict[str, int] = {}
        for _id, text, _values in (tests if ngram_tests is None else ngram_tests):
            self._grams |= _ngrams(text, ngram)
        for _id, text, values in tests:
            for v in {v.lower() for v in values if len(v) >= min_value_chars}:
                rows_with[v] = rows_with.get(v, 0) + 1
        self._values = {v for v, n in rows_with.items() if value_max_test_rows is None or n <= value_max_test_rows}

    def reason(self, text: str, values: list[str], check_values: bool = True) -> str | None:
        if " ".join(text.lower().split()) in self._texts:
            return "equals a test text"
        shared = len(_ngrams(text, self.n) & self._grams)
        if shared > self.max_shared:
            return f"shares {shared} {self.n}-grams with a test row"
        for v in values if check_values else ():
            if len(v) >= self.min_value and v.lower() in self._values:
                return f"value {v!r} appears in a test set"
        return None


def _canon(label: str) -> str:
    return " ".join(label.replace("_", " ").lower().split())


def conflict_groups(labels, extra=()) -> dict[str, int]:
    """label -> group id. Labels that are spellings of one another (first_name / 'first name') or that the config links
    (a full name and its parts) share a group; a label of the same group as a positive must never be used as its negative."""
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_canon: dict[str, str] = {}
    for lab in labels:
        parent.setdefault(lab, lab)
        c = _canon(lab)
        if c in by_canon:
            parent[find(lab)] = find(by_canon[c])
        by_canon.setdefault(c, lab)
    for grp in extra:
        present = [g for g in grp if g in parent]
        for other in present[1:]:
            parent[find(other)] = find(present[0])
    ids: dict[str, int] = {}
    return {lab: ids.setdefault(find(lab), len(ids)) for lab in labels}


def pick_negatives(positives, pool, groups, rng, max_k: int, hints=(), max_total: int | None = None) -> list[str]:
    """Explicit negative label types for one row: up to one per positive type (ratio 0..1 like the library default), capped at max_k,
    never from a conflict group of any positive. max_total caps positives + negatives together (the trainer's label_sampling.max_types),
    so the collator never has to drop a positive type to fit its label list."""
    pos = sorted(set(positives))
    k_cap = max(0, min(max_k, max_total - len(pos))) if max_total is not None else max_k
    if not pos:       # a no-PII row: GLiNER would otherwise train it against an empty type list; use the keyword's label (hint) plus others
        out = [h for h in dict.fromkeys(hints) if h in groups][:k_cap]
        rest = sorted(set(pool) - set(out))
        k = min(len(rest), rng.randint(min(max(1, len(out)), k_cap), k_cap) - len(out))
        return out + rng.sample(rest, max(0, k)) if k_cap else []
    if k_cap == 0:
        return []
    blocked = {groups[p] for p in pos if p in groups}
    cands = sorted({p for p in pool if groups.get(p) not in blocked})
    k = min(k_cap, rng.randint(0, len(pos)), len(cands))
    return rng.sample(cands, k)


def strip_keyword_prefix(text: str, start: int, end: int, pattern: str, keep_if: str = "") -> tuple[int, int]:
    """A tagged value must not contain its own keyword ("DEA No: LL7400131" -> "LL7400131"). Returns the narrowed (start, end);
    unchanged when nothing follows the keyword or the value matches keep_if."""
    import re
    value = text[start:end]
    if keep_if and re.search(keep_if, value):
        return start, end
    m = re.match(pattern, value)
    if not m or m.end() >= len(value.rstrip()):
        return start, end
    return start + m.end(), end
