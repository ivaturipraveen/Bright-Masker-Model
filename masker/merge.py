"""Check every provable value, then settle overlaps with one fixed rule.

1. Check first. A regex value that fails its check is dropped: it never was that kind. A model value that fails keeps its words but
   loses that label; it is returned in `rejected` so the caller can ask the model again. A model value is never thrown away.
2. One ranking decides every overlap: proven value (longer first, then `priority`) > model score > longer > entity id > position.
   The ranking is a total order, so the order in which spans arrive cannot change the result.
3. A span that partly overlaps a better one loses the shared part; its other words are returned as `leftovers`, to be asked again.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import replace

from masker.config import Entity
from masker.types import Span
from masker.validators import VALIDATORS

Region = tuple[int, int, str]               # start, end, entity id


def _trim(s: Span) -> Span:
    text = s.text.strip()
    start = s.start + len(s.text) - len(s.text.lstrip())
    return replace(s, text=text, start=start, end=start + len(text))


def _shrink(text: str, a: int, b: int) -> tuple[int, int]:
    """[a, b) without punctuation and spaces at its edges."""
    while a < b and not text[a].isalnum():
        a += 1
    while b > a and not text[b - 1].isalnum():
        b -= 1
    return a, b


def _with_context(s: Span, entities: dict[str, Entity], text: str, window: tuple[int, int]) -> Span:
    """A model label that needs a context word nearby and has none becomes its fallback label."""
    e = entities[s.entity_id]
    if not e.requires_context or s.source != "ner":
        return s
    near = text[max(0, s.start - window[0]):s.end + window[1]].lower()
    if any(re.search(r"(?<!\w)" + re.escape(w.lower()) + (r"(?!\w)" if w[-1:].isalnum() else ""), near) for w in e.requires_context):
        return s
    return replace(s, entity_id=e.fallback_entity)


def _uncovered(starts: list[int], ends: list[int], a: int, b: int) -> list[tuple[int, int]]:
    """Parts of [a, b) not covered by the kept intervals (disjoint, sorted by start)."""
    out, cur = [], a
    k = max(bisect.bisect_right(starts, a) - 1, 0)
    while k < len(starts) and starts[k] < b:
        if ends[k] > cur:
            if starts[k] > cur:
                out.append((cur, starts[k]))
            cur = max(cur, ends[k])
        k += 1
    return out + [(cur, b)] if cur < b else out


def merge(spans: list[Span], entities: dict[str, Entity], text: str, window: tuple[int, int]) -> tuple[list[Span], list[Region], list[Region]]:
    """-> (kept: disjoint and sorted, leftovers, rejected). `window`: characters before and after a value searched for a context word."""
    ranked, failed = [], []
    for s in (_with_context(_trim(s), entities, text, window) for s in spans):
        if not s.text:
            continue
        e = entities[s.entity_id]
        if e.check and not VALIDATORS[e.check](s.text):
            if s.source == "ner":
                failed.append(s)
            continue
        proven = bool(e.check) or s.source == "pattern"
        length = s.end - s.start
        ranked.append(((not proven, -length if proven else 0, -s.confidence, e.priority if proven else 0, -length, s.entity_id, s.start, s.source), s))
    ranked.sort(key=lambda r: r[0])

    starts, ends, kept = [], [], []
    leftovers, rejected = set(), set()

    def pieces(s: Span) -> list[Region]:
        shrunk = (_shrink(text, a, b) for a, b in _uncovered(starts, ends, s.start, s.end))
        return [(a, b, s.entity_id) for a, b in shrunk if b - a >= 2]

    for _, s in ranked:
        if _uncovered(starts, ends, s.start, s.end) == [(s.start, s.end)]:
            k = bisect.bisect_left(starts, s.start)
            starts.insert(k, s.start)
            ends.insert(k, s.end)
            kept.append(s)
        else:
            leftovers.update(pieces(s))
    for s in failed:        # a proven value of the same kind inside it means only the edges were wrong
        same_kind = any(k.entity_id == s.entity_id and k.start < s.end and s.start < k.end for k in kept)
        (leftovers if same_kind else rejected).update(pieces(s))
    return sorted(kept, key=lambda s: s.start), sorted(leftovers), sorted(rejected)


def add_repeats(text: str, kept: list[Span], min_chars: int) -> list[Span]:
    """Every other whole-word mention of a found value gets the same label: a name found once must not stay readable in the next sentence."""
    out, taken = list(kept), sorted((s.start, s.end) for s in kept)
    for s in sorted(kept, key=lambda s: (-len(s.text), s.start, s.entity_id)):
        if len(s.text) < min_chars:
            continue
        for m in re.finditer(r"(?<!\w)" + re.escape(s.text) + r"(?!\w)", text):
            a, b = m.span()
            k = bisect.bisect_right(taken, (a, len(text) + 1))
            if (k and taken[k - 1][1] > a) or (k < len(taken) and taken[k][0] < b):
                continue
            bisect.insort(taken, (a, b))
            out.append(replace(s, start=a, end=b))
    return sorted(out, key=lambda s: s.start)
