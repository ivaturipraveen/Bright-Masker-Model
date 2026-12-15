"""Label resolver (BM-185): a second NER pass that fixes the LABEL of a finished span.

Why: each detector's hit is final and the merger picks the label by a fixed order, so about 15-18% of masks sit on the right value with the wrong
label. For a span whose entity has known look-alikes (a per-model data file), this asks the SAME fine-tuned GLiNER, on a short window around the
span and with ONLY those labels, "which one is it?" The answer changes the label when it beats the current label by `label_resolver_margin`.

Guarantees (each has a test in tests/unit/test_label_resolver.py):
  * label only: a span's text, start, end and the span count never change, so this step cannot make a value visible;
  * it never relabels into an entity the caller did not select, or one that is not enabled;
  * on any error or timeout every label stays as the merger chose it (the masks are untouched, so nothing leaks); the failure is logged;
  * work per request is bounded (`label_resolver_max_spans`, `label_resolver_timeout_s`, window <= `gliner_max_chunk_chars`).
Complexity: O(spans) windows, scored in batches by the NER layer's own bounded worker slots; no quadratic step.
"""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Awaitable, Callable, Optional, Sequence

from config import AppConfig
from exceptions import ConfigValidationError
from models.schemas import DetectedSpan
from utils.logger import get_logger

log = get_logger(__name__)

SCHEMA = 1
# (windows, labels) -> for every window the entities the model found: {"start", "end", "label", "score"} (offsets inside the window)
Scorer = Callable[[Sequence[str], Sequence[str]], Awaitable[list[list[dict]]]]


def load_candidates(path: str | Path, config: AppConfig) -> dict[str, tuple[str, ...]]:
    """Read and validate the per-model look-alike map: entity id -> (its own gliner label, then the look-alikes' labels)."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        raise ConfigValidationError(f"label resolver is on but its candidates file is missing: {path or '(LABEL_RESOLVER_CANDIDATES_PATH is empty)'}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigValidationError(f"label resolver candidates file {p} is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("candidates"), dict):
        raise ConfigValidationError(f"{p}: expected schema {SCHEMA} with a `candidates` object")
    ents = config.entities_by_id
    unknown = sorted({i for k, v in doc["candidates"].items() for i in [k, *v] if i not in ents or not ents[i].gliner_label})
    if unknown:
        raise ConfigValidationError(f"{p}: entity ids unknown to this model's entity list (or without a gliner_label): {unknown}. "
                                    "The map belongs to one model profile; rebuild it for this one.")
    return {k: tuple(ents[i].gliner_label for i in (k, *v)) for k, v in doc["candidates"].items() if v}


class LabelResolver:
    def __init__(self, config: AppConfig, scorer: Scorer) -> None:
        self._cfg = config
        self._scorer = scorer
        self._labels = load_candidates(config.label_resolver_candidates_path, config)
        self._label_to_id = config.gliner_label_to_entity_id

    async def resolve(self, text: str, spans: list[DetectedSpan], entity_ids: Optional[set[str]] = None) -> list[DetectedSpan]:
        st = self._cfg
        work: list[tuple[int, int, tuple[str, ...]]] = []                  # (span index, window start, labels)
        for i, s in enumerate(spans):
            labels = self._labels.get(s.entity_id)
            if not labels:
                continue
            lo, hi = max(0, s.start - st.label_resolver_window_chars), min(len(text), s.end + st.label_resolver_window_chars)
            if hi - lo > st.gliner_max_chunk_chars:                        # would not fit one model window: leave it (counted below)
                continue
            work.append((i, lo, labels))
        skipped_cap = max(0, len(work) - st.label_resolver_max_spans)
        work = work[:st.label_resolver_max_spans]
        if not work:
            return list(spans)
        try:
            scored = await asyncio.wait_for(self._score(text, spans, work), timeout=st.label_resolver_timeout_s)
        except Exception as exc:                                           # noqa: BLE001 - every failure keeps the original labels
            log.error("label_resolver_failed", error=type(exc).__name__, spans=len(work))
            return list(spans)
        out, changed = list(spans), 0
        for (i, lo, labels), ents in zip(work, scored):
            s = spans[i]
            new = self._pick(s, lo, labels, ents, entity_ids)
            if new is not None:
                out[i], changed = s.model_copy(update={"entity_id": new, "display_name": self._cfg.entities_by_id[new].display_name}), changed + 1
        log.info("label_resolver_done", scored=len(work), relabelled=changed, skipped_over_cap=skipped_cap)
        return out

    async def _score(self, text: str, spans: list[DetectedSpan], work: list) -> list[list[dict]]:
        st = self._cfg
        results: list[list[dict]] = [[] for _ in work]
        groups: dict[tuple[str, ...], list[int]] = defaultdict(list)       # one model call shape per label set
        for k, (_, _, labels) in enumerate(work):
            groups[labels].append(k)

        async def run(labels: tuple[str, ...], ks: list[int]) -> None:
            windows = []
            for k in ks:
                i, lo, _ = work[k]
                windows.append(text[lo:min(len(text), spans[i].end + st.label_resolver_window_chars)])
            res = await self._scorer(windows, list(labels))
            if len(res) != len(ks):
                raise RuntimeError("scorer returned the wrong number of windows")
            for k, ents in zip(ks, res):
                results[k] = ents

        size = max(1, st.label_resolver_batch_size)
        await asyncio.gather(*[run(labels, ks[b:b + size]) for labels, ks in groups.items() for b in range(0, len(ks), size)])
        return results

    def _pick(self, s: DetectedSpan, lo: int, labels: tuple[str, ...], ents: list[dict], entity_ids: Optional[set[str]]) -> Optional[str]:
        a, b = s.start - lo, s.end - lo
        score = {l: 0.0 for l in labels}
        for e in ents:
            if e["label"] in score and e["start"] < b and a < e["end"]:
                score[e["label"]] = max(score[e["label"]], float(e["score"]))
        best = labels[0]                                                   # the current label wins ties
        for l in labels[1:]:
            if score[l] > score[best]:
                best = l
        if best == labels[0] or score[best] - score[labels[0]] < self._cfg.label_resolver_margin:
            return None
        target = self._label_to_id.get(best)
        if target is None or (entity_ids is not None and target not in entity_ids):
            return None
        return target


def maybe_resolver(config: AppConfig, scorer: Scorer) -> Optional[LabelResolver]:
    """The resolver when LABEL_RESOLVER_ENABLED is on (a bad candidates file then stops startup), otherwise None: production behaviour unchanged."""
    return LabelResolver(config, scorer) if config.label_resolver_enabled else None
