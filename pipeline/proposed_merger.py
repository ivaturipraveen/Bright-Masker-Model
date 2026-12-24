"""Merge for the proposed design (MASK_DESIGN=proposed).

Rules:
1. The check of a bucket A entity (`proof: true`, a validator) runs on every span of it, from the regex or the model, before any overlap is decided.
   A regex value that fails was never the value (vetoed). A model span that fails keeps its words but loses that label: it is handed back in
   `rejected` (start, end, failed entity id) for the caller to ask the model again without that label. A model span is never deleted.
   With `failed_check_keeps` in the yaml, a model span of the right shape keeps its label as an ordinary, unproven model answer.
2. One fixed ranking key decides every overlap: proven value (passed its check, or a strict-format regex; longer first, then yaml priority) >
   model score > longer span > entity id > position. Priority only orders proven values; model answers are decided by their score.
   The key is a total order, so the result does not depend on the order the spans arrive in.
3. Edges by evidence: a span that partly overlaps a better one keeps nothing of the shared part. Its uncovered words are returned as
   leftovers (start, end, entity id) for the caller to re-score with the model; they are not masked blindly and not silently dropped.
4. `last_resort` entities (labels the request did not ask for, reached as a fallback label) rank below every other model span and mask only
   the words nothing else covers.
O(n log n) for n spans.
"""
from __future__ import annotations

import bisect
import re

from config import EntityConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger
from pipeline.validators import VALIDATORS
from utils.logger import get_logger

log = get_logger(__name__)

Leftover = tuple[int, int, str]
_NO_PRIORITY = 99


def _validator(cfg: EntityConfig | None):
    if cfg is None:
        return None
    if cfg.proof_match:
        return lambda v: re.fullmatch(cfg.proof_match, v) is not None
    name = cfg.proof_check or (cfg.evidence.validator if cfg.evidence else None)
    return VALIDATORS[name] if name else None


def _trimmed(s: DetectedSpan) -> DetectedSpan:
    lead = len(s.text) - len(s.text.lstrip())
    value = s.text.strip()
    if len(value) == len(s.text):
        return s
    return s.model_copy(update={"text": value, "start": s.start + lead, "end": s.start + lead + len(value)})


def _shrink(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and not text[a].isalnum():
        a += 1
    while b > a and not text[b - 1].isalnum():
        b -= 1
    return a, b


class ProposedMerger:
    rejected: list[Leftover] = []          # set by every merge(): model spans whose label failed its check (see rule 1)

    def merge(self, spans: list[DetectedSpan], entity_configs: dict[str, EntityConfig],
              text: str, last_resort: frozenset[str] = frozenset()) -> tuple[list[DetectedSpan], list[Leftover]]:
        ranked: list[tuple[tuple, DetectedSpan]] = []
        failed: list[DetectedSpan] = []
        # A context-gated label (yaml requires_context) with none of its words nearby becomes its fallback label: relabel, never drop.
        spans = SpanMerger()._apply_context_requirements([_trimmed(s) for s in spans], entity_configs, text)
        for s in spans:
            if not s.text:
                continue
            cfg = entity_configs.get(s.entity_id)
            bucket_a = bool(cfg and cfg.proof)
            check = _validator(cfg) if bucket_a else None
            passed = check(s.text) if check is not None else None
            if passed is False and not (s.source != "pattern" and cfg.failed_check_keeps and re.fullmatch(cfg.failed_check_keeps, s.text)):
                if s.source == "pattern":
                    log.debug("proof_vetoed", entity_id=s.entity_id)
                else:
                    failed.append(s)
                continue
            proven = bool(passed) or (bucket_a and check is None and s.source == "pattern")
            # Among proven values the longer one ranks first: a proven value inside another (an email inside a connection string) is part of it.
            key = (not proven, s.entity_id in last_resort, s.start - s.end if proven else 0, -s.confidence,
                   (cfg.priority if cfg else _NO_PRIORITY) if proven else 0, s.start - s.end, s.entity_id, s.start, s.source, s.detector)
            ranked.append((key, s))
        ranked.sort(key=lambda t: t[0])

        starts: list[int] = []
        ends: list[int] = []
        kept: list[DetectedSpan] = []
        leftovers: set[Leftover] = set()
        for _, s in ranked:
            pieces = self._uncovered(starts, ends, s.start, s.end)
            if pieces == [(s.start, s.end)]:
                k = bisect.bisect_left(starts, s.start)
                starts.insert(k, s.start)
                ends.insert(k, s.end)
                kept.append(s)
                continue
            for a, b in pieces:
                a, b = _shrink(text, a, b)
                if b - a >= 2:
                    leftovers.add((a, b, s.entity_id))
                    if s.entity_id in last_resort:
                        k = bisect.bisect_left(starts, a)
                        starts.insert(k, a)
                        ends.insert(k, b)
                        kept.append(s.model_copy(update={"text": text[a:b], "start": a, "end": b}))
        # A model span whose label failed its check: if a kept value of the same kind sits inside it, only its edges were wrong (normal
        # leftovers). Otherwise the words nothing else covers go back to be labelled again without the failed label.
        rejected: set[Leftover] = set()
        for s in failed:
            same_kind = any(k.entity_id == s.entity_id and k.start < s.end and s.start < k.end for k in kept)
            for a, b in self._uncovered(starts, ends, s.start, s.end):
                a, b = _shrink(text, a, b)
                if b - a >= 2:
                    (leftovers if same_kind else rejected).add((a, b, s.entity_id))
        self.rejected = sorted(rejected)
        kept.sort(key=lambda s: (s.start, s.end))
        return kept, sorted(leftovers)

    @staticmethod
    def _uncovered(starts: list[int], ends: list[int], a: int, b: int) -> list[tuple[int, int]]:
        """Parts of [a, b) not covered by the kept, disjoint, start-sorted intervals."""
        out: list[tuple[int, int]] = []
        k = max(bisect.bisect_right(starts, a) - 1, 0)
        cur = a
        while k < len(starts) and starts[k] < b:
            if ends[k] > cur:
                if starts[k] > cur:
                    out.append((cur, starts[k]))
                cur = max(cur, ends[k])
            k += 1
        if cur < b:
            out.append((cur, b))
        return out


def propagate_repeats(text: str, kept: list[DetectedSpan], min_chars: int) -> list[DetectedSpan]:
    """Every other whole-word mention of a found value is masked with the same label: a name found once must not stay readable
    in the next sentence. Values shorter than `min_chars` are not spread. Kept spans win; the result is start-sorted and disjoint."""
    out = list(kept)
    taken = sorted((s.start, s.end) for s in kept)
    for s in sorted(kept, key=lambda x: (-len(x.text), x.start, x.entity_id)):
        if len(s.text) < min_chars:
            continue
        for m in re.finditer(r"(?<!\w)" + re.escape(s.text) + r"(?!\w)", text):
            a, b = m.start(), m.end()
            k = bisect.bisect_right(taken, (a, len(text) + 1))
            if (k and taken[k - 1][1] > a) or (k < len(taken) and taken[k][0] < b):
                continue
            bisect.insort(taken, (a, b))
            out.append(s.model_copy(update={"start": a, "end": b}))
    return sorted(out, key=lambda x: (x.start, x.end))
