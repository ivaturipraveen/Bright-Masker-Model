from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Optional

import structlog

from config import AppConfig
from exceptions import LayerFailureError
from models.schemas import DetectedSpan, PipelineOutput, ProcessingStats
from pipeline.label_resolver import LabelResolver, maybe_resolver
from pipeline.masking_engine import MaskingEngine
from pipeline.ner_layer import NerLayer
from pipeline.pattern_layer import PatternLayer, pattern_timings
from pipeline.preprocessor import Preprocessor
from pipeline.proposed_merger import ProposedMerger, propagate_repeats
from pipeline.span_merger import SpanMerger
from utils.offset_text import read
from utils.logger import (
    get_logger,
    log_line,
    log_pipeline_summary,
    log_request_start,
    log_step_header,
    log_step_timing,
)

log = get_logger(__name__)

_ENT_INDENT = "               "
_GAP = "\ue000"      # stands for a masked character in the self-check: a private-use character, so no word, space or value pattern contains it


def _entity_count_lines(spans: list[DetectedSpan]) -> list[str]:
    counts: dict[str, int] = {}
    for s in spans:
        counts[s.entity_id] = counts.get(s.entity_id, 0) + 1
    if not counts:
        return [_ENT_INDENT + "—"]
    items = [f"{k}:{v}" for k, v in sorted(counts.items())]
    sep = "  |  "
    lines: list[str] = []
    row: list[str] = []
    row_len = 0
    limit = 65
    for item in items:
        added = len(item) + (len(sep) if row else 0)
        if row_len + added > limit and row:
            lines.append(_ENT_INDENT + sep.join(row))
            row = [item]
            row_len = len(item)
        else:
            row.append(item)
            row_len += added
    if row:
        lines.append(_ENT_INDENT + sep.join(row))
    return lines


def _trim_multiline_spans(
    spans: list[DetectedSpan],
    no_multiline_ids: frozenset[str],
) -> list[DetectedSpan]:
    result: list[DetectedSpan] = []
    for span in spans:
        if span.entity_id in no_multiline_ids and "\n" in span.text:
            nl = span.text.index("\n")
            trimmed = span.text[:nl].rstrip()
            if len(trimmed) < 2:
                continue
            result.append(span.model_copy(update={"text": trimmed, "end": span.start + len(trimmed)}))
        else:
            result.append(span)
    return result


def _trim_edge_whitespace(spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Final check before masking: no span may start or end with whitespace.

    Early merge steps already strip it, but widening and union steps can add it back, and then the
    mask swallows the space ("Kevin Brown TX" became "[PERSON 1][STATE 1]"). Done here, last, so the
    guarantee does not depend on which merge rule ran.
    """
    result: list[DetectedSpan] = []
    for span in spans:
        stripped = span.text.strip()
        if not stripped:
            continue
        if len(stripped) == len(span.text):
            result.append(span)
            continue
        lead = len(span.text) - len(span.text.lstrip())
        result.append(span.model_copy(update={"text": stripped, "start": span.start + lead,
                                              "end": span.start + lead + len(stripped)}))
    return result


def compile_leading_words(config: AppConfig) -> dict[str, re.Pattern]:
    """One regex per entity that lists `strip_leading_words` (yaml); built once at startup."""
    out: dict[str, re.Pattern] = {}
    for e in config.entities_by_id.values():
        if e.strip_leading_words:
            words = "|".join(re.escape(w) for w in sorted(e.strip_leading_words, key=len, reverse=True))
            out[e.id] = re.compile(rf"^(?:{words})\.?\s+", re.IGNORECASE)
    return out


def _trim_leading_words(spans: list[DetectedSpan], patterns: dict[str, re.Pattern]) -> list[DetectedSpan]:
    """Cut a leading title ("Dr. ") off a name span so the mask starts at the name. Never empties a span (it would then unmask text): such a span is kept."""
    result: list[DetectedSpan] = []
    for span in spans:
        rx = patterns.get(span.entity_id)
        m = rx.match(span.text) if rx else None
        if m is None or not span.text[m.end():].strip():
            result.append(span)
            continue
        result.append(span.model_copy(update={"text": span.text[m.end():], "start": span.start + m.end()}))
    return result


_ORDER_ID_CONTEXT_RE = re.compile(
    r"\b(?:order|booking|reference|ref|confirmation|ticket|tracking|invoice|transaction)"
    r"\s*(?:id|no\.?|number|#)?\s*[:#]?\s*$",
    re.IGNORECASE,
)


def _relabel_order_ids(
    text: str, spans: list[DetectedSpan], config: AppConfig, entity_ids: set[str] | None = None,
) -> list[DetectedSpan]:
    """A Luhn-valid number right after "Order ID" / "Booking ref" is a reference, not a card. The source entities are `booking_reference.relabel_from` (yaml).

    Only when the caller wants references masked: with a selection that leaves out
    booking_reference the relabel would make the filter drop the span, and a real
    card number would leak. Then it stays a card.
    """
    ref = config.entities_by_id.get("booking_reference")
    if ref is None or (entity_ids is not None and ref.id not in entity_ids):
        return spans
    return [
        s.model_copy(update={"entity_id": ref.id, "display_name": ref.display_name})
        if s.entity_id in ref.relabel_from
        and _ORDER_ID_CONTEXT_RE.search(text[max(0, s.start - 30):s.start])
        else s
        for s in spans
    ]


class PiiMaskingPipeline:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._initialized = False
        self.preprocessor: Optional[Preprocessor] = None
        self.pattern_layer: Optional[PatternLayer] = None
        self.ner_layer: Optional[NerLayer] = None
        self.span_merger: Optional[SpanMerger] = None
        self.masking_engine: Optional[MaskingEngine] = None
        self.label_resolver: Optional[LabelResolver] = None
        self._no_multiline_ids: frozenset[str] = frozenset()
        self._leading_words = compile_leading_words(config)   # yaml `strip_leading_words`

    async def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._no_multiline_ids = self._config.single_line_ids

        self.preprocessor = Preprocessor(self._config)
        self.pattern_layer = PatternLayer(self._config)
        self.ner_layer = NerLayer(self._config)
        await self.ner_layer.initialize()
        self.span_merger = SpanMerger()
        self.masking_engine = MaskingEngine(self._config)
        self.label_resolver = maybe_resolver(self._config, self.ner_layer.score_windows)   # None unless LABEL_RESOLVER_ENABLED
        self._initialized = True
        log.info("pipeline_initialized", entities=len(self._config.entities))

    async def _merge_proposed(self, text: str, spans: list[DetectedSpan], detection_ids, entity_ids) -> list[DetectedSpan]:
        """Evidence merge; the leftover words of partly overlapping spans are asked to the model again, then merged once more."""
        merger, cfgs = ProposedMerger(), self._config.entities_by_id
        last_resort = self._config.on_request_ids.difference(entity_ids or ())
        kept, leftovers = await asyncio.to_thread(merger.merge, spans, cfgs, text, last_resort)
        rejected = merger.rejected                     # model values whose label failed its check: asked again without that label
        if leftovers or rejected:
            extra = await self.ner_layer.rescore(text, leftovers + rejected, detection_ids)
            extra = [x for x in extra if not any(a <= x.start and x.end <= b and x.entity_id == e for a, b, e in rejected)]
            if entity_ids is not None:
                extra = [x for x in extra if x.entity_id in entity_ids]
            kept, _ = await asyncio.to_thread(merger.merge, kept + extra, cfgs, text, last_resort)
            # Still unlabelled after asking again (or the new label failed too): masked as the configured fallback, never left visible.
            fallback = self._config.global_config.failed_check_fallback_entity
            gaps: list[tuple[int, int]] = []
            for a, b in sorted({(a, b) for a, b, _ in rejected + merger.rejected if not any(k.start < b and a < k.end for k in kept)}):
                if gaps and a <= gaps[-1][1]:
                    gaps[-1] = (gaps[-1][0], max(gaps[-1][1], b))     # overlapping pieces become one masked value
                else:
                    gaps.append((a, b))
            if gaps:
                fb_cfg = cfgs[fallback]
                kept = sorted(kept + [DetectedSpan(text=text[a:b], start=a, end=b, entity_id=fallback, display_name=fb_cfg.display_name,
                                                   confidence=0.0, source="ner", detector="gliner", match_length=b - a)
                                      for a, b in gaps], key=lambda s: (s.start, s.end))
        return kept

    async def _self_check(self, raw: str, language: str, spans: list[DetectedSpan], masked_spans, proof_ids) -> None:
        """After masking: every span masked, spans in range and disjoint, and no proven (bucket A) value in what stays visible (the text with
        every masked range blanked, so the check does not depend on the masking style). Otherwise the request fails (503): a wrong answer must
        never look like a masked one. Works on the caller's own text. Logs entity ids only, never values."""
        if len(masked_spans) != len(spans):
            log.error("self_check_unmasked_span", spans=len(spans), masked=len(masked_spans))
            raise LayerFailureError("self-check: a found value was not masked")
        visible, last = list(raw), 0
        for s in sorted(masked_spans, key=lambda x: x.start):
            if not (last <= s.start < s.end <= len(raw)):
                log.error("self_check_bad_span", entity_id=s.entity_id)
                raise LayerFailureError("self-check: overlapping or out-of-range span")
            visible[s.start:s.end] = _GAP * (s.end - s.start)
            last = s.end

        async def values_left(gap: str) -> list[DetectedSpan]:
            seen = (await asyncio.to_thread(read, "".join(visible).replace(_GAP, gap))).text
            found = await self.pattern_layer.analyze(seen, language, proof_ids, use_presidio=False)
            return (await asyncio.to_thread(ProposedMerger().merge, found, self._config.entities_by_id, seen))[0]   # checksum failures are not values

        left = await values_left(" ")
        if left:       # a space lets a keyword before a masked value reach the next ordinary word: a real value is also found when the gap is solid
            solid = {s.text.replace(_GAP, " ").strip() for s in await values_left(_GAP)}
            left = [s for s in left if s.text.strip() in solid]
        if left:
            log.error("self_check_value_left", entity_ids=sorted({s.entity_id for s in left}))
            raise LayerFailureError("self-check: a proven value is still in the masked text")

    async def process(
        self,
        text: str,
        progress_queue: asyncio.Queue | None = None,
        entity_ids: set[str] | None = None,
    ) -> PipelineOutput:
        await self._ensure_initialized()

        doc_id = uuid.uuid4().hex[:8]
        structlog.contextvars.bind_contextvars(doc_id=doc_id)

        timings: list = []
        token = pattern_timings.set(timings)
        try:
            return await self._process(text, doc_id, progress_queue, entity_ids, timings)
        finally:
            pattern_timings.reset(token)
            structlog.contextvars.clear_contextvars()

    async def _process(
        self,
        text: str,
        doc_id: str,
        progress_queue: asyncio.Queue | None = None,
        entity_ids: set[str] | None = None,
        timings: list | None = None,
    ) -> PipelineOutput:

        async def emit(event: dict) -> None:
            if progress_queue is not None:
                await progress_queue.put(event)

        t0 = log_request_start(doc_id, len(text))
        log.info("pipeline_start", chars=len(text))

        # ── [1/4] Preprocessor ────────────────────────────────────────────────
        log_step_header(1, 4, "PREPROCESSOR")
        t1 = time.perf_counter()

        # Proposed design: the detectors read a tidied copy with an offset map, and the caller's own text is what gets masked.
        proposed = self._config.mask_design == "proposed"
        preprocessed = await self.preprocessor.process(text)
        reading = await asyncio.to_thread(read, text) if proposed else None
        if reading is not None:
            preprocessed.text = reading.text

        pre_s = time.perf_counter() - t1
        log_line(f"  language : {preprocessed.language}")
        log_line(f"  format   : {preprocessed.format}")
        log_line(f"  chars    : {len(preprocessed.text):,}")
        log_step_timing(pre_s, True)

        await emit({"type": "progress", "step": 1, "name": "preprocessor",
                    "ms": round(pre_s * 1000, 1),
                    "language": preprocessed.language,
                    "format": preprocessed.format,
                    "chars": len(preprocessed.text)})

        # ── [2/4] Pattern + NER (parallel) ───────────────────────────────────
        log_step_header(2, 4, "PATTERN + NER", "parallel")
        t2 = time.perf_counter()

        # Regex and Presidio run only for what the request needs plus the helper entities that can become it. The post-filter below stays.
        detection_ids = self._config.detection_ids(frozenset(entity_ids) if entity_ids is not None else None)
        # Proposed design: only bucket A regexes run (no Presidio); every other entity is the model's call.
        proof_ids = self._config.proof_ids if detection_ids is None else detection_ids & self._config.proof_ids

        async def _timed_pattern():
            t = time.perf_counter()
            if proposed:
                spans = await self.pattern_layer.analyze(preprocessed.text, preprocessed.language, proof_ids, use_presidio=False)
            else:
                spans = await self.pattern_layer.analyze(preprocessed.text, preprocessed.language, detection_ids)
            return spans, (time.perf_counter() - t) * 1000

        async def _timed_ner():
            t = time.perf_counter()
            spans = await self.ner_layer.analyze(preprocessed.text, detection_ids)       # a label subset only when NER_LABEL_SUBSET is on
            return spans, (time.perf_counter() - t) * 1000

        _pat_result, _ner_result = await asyncio.gather(
            _timed_pattern(), _timed_ner(), return_exceptions=True
        )

        # Fail safe: a layer that errored found nothing, which is not the same as
        # "no PII"; returning its text as masked would leak. Raise; the API answers 503.
        for name, res in (("pattern", _pat_result), ("ner", _ner_result)):
            if isinstance(res, BaseException):
                log.error(f"{name}_layer_failed", error=str(res)[:200])
                raise LayerFailureError(f"{name} layer failed: {type(res).__name__}") from res
        pattern_spans, pattern_ms = _pat_result
        ner_spans, ner_ms = _ner_result

        if not proposed:       # keyword-driven steps belong to the current design only
            ner_spans = await self.ner_layer.rescan_name_lists(
                preprocessed.text, ner_spans, pattern_spans, entity_ids)
            pattern_spans = _relabel_order_ids(preprocessed.text, pattern_spans, self._config, entity_ids)
            ner_spans = _relabel_order_ids(preprocessed.text, ner_spans, self._config, entity_ids)
        # Split multi-line spans BEFORE the merge: a span broken across lines
        # would otherwise win an overlap and then be cut, leaking the other span.
        pattern_spans = _trim_multiline_spans(pattern_spans, self._no_multiline_ids)
        ner_spans = _trim_multiline_spans(ner_spans, self._no_multiline_ids)

        local_s = time.perf_counter() - t2

        # Per-request selection: drop unselected entities BEFORE the merge so an
        # unselected span can't win an overlap against a selected one.
        # shortcut: detection still runs for all entities (no speed-up), narrow NER labels if needed.
        if entity_ids is not None:
            pattern_spans = [x for x in pattern_spans if x.entity_id in entity_ids]
            ner_spans = [x for x in ner_spans if x.entity_id in entity_ids]

        log_line(f"  pattern  : {len(pattern_spans):>3} spans  ({pattern_ms:.0f} ms)")
        for _l in _entity_count_lines(pattern_spans):
            log_line(_l)
        log_line(f"  ner      : {len(ner_spans):>3} spans  ({ner_ms:.0f} ms)")
        for _l in _entity_count_lines(ner_spans):
            log_line(_l)
        log_step_timing(local_s, True)

        await emit({"type": "progress", "step": 2, "name": "pattern_ner",
                    "ms": round(local_s * 1000, 1),
                    "pattern_spans": len(pattern_spans),
                    "ner_spans": len(ner_spans)})

        # ── [3/4] Merge + Filter ──────────────────────────────────────────────
        log_step_header(3, 4, "MERGE + FILTER")
        t3 = time.perf_counter()

        if proposed:
            merged = await self._merge_proposed(preprocessed.text, pattern_spans + ner_spans, detection_ids, entity_ids)
        else:
            merged = await asyncio.to_thread(
                self.span_merger.merge_all,
                pattern_spans + ner_spans, self._config.entities_by_id, preprocessed.text,
            )
        merged = _trim_multiline_spans(merged, self._no_multiline_ids)
        merged = _trim_leading_words(_trim_edge_whitespace(merged), self._leading_words)
        if proposed:
            merged = await asyncio.to_thread(propagate_repeats, preprocessed.text, merged, self._config.repeat_min_chars)
        elif self.label_resolver is not None:
            # Label only: never drops or moves a span. The trims run again because the new label may carry a no-multiline rule.
            merged = await self.label_resolver.resolve(preprocessed.text, merged, entity_ids)
            merged = _trim_leading_words(_trim_edge_whitespace(_trim_multiline_spans(merged, self._no_multiline_ids)), self._leading_words)

        t3_s = time.perf_counter() - t3
        log_line(f"  input    : {len(pattern_spans) + len(ner_spans)} spans")
        log_line(f"  output   : {len(merged)} spans")
        for _l in _entity_count_lines(merged):
            log_line(_l)
        log_step_timing(t3_s, True)

        await emit({"type": "progress", "step": 3, "name": "merge",
                    "ms": round(t3_s * 1000, 1),
                    "spans_final": len(merged)})

        # ── [4/4] Masking ─────────────────────────────────────────────────────
        log_step_header(4, 4, "MASKING")
        t4 = time.perf_counter()

        masked_source = preprocessed.text
        if reading is not None:
            masked_source = text
            merged = [s.model_copy(update=dict(zip(("start", "end"), reading.original_span(s.start, s.end)))) for s in merged]
        masked_text, masked_spans = await asyncio.to_thread(self.masking_engine.mask, masked_source, merged)

        if proposed:
            await self._self_check(text, preprocessed.language, merged, masked_spans, proof_ids)

        t4_s = time.perf_counter() - t4
        log_line(f"  masked   : {len(masked_spans)} entities")
        log_step_timing(t4_s, True)

        await emit({"type": "progress", "step": 4, "name": "masking",
                    "ms": round(t4_s * 1000, 1),
                    "entities_masked": len(masked_spans)})

        # ── Summary ───────────────────────────────────────────────────────────
        total_s = time.perf_counter() - t0
        ner_model = getattr(self._config, "fine_tuned_model_path", "") or self._config.gliner_model_name

        log_pipeline_summary(
            total_s=total_s,
            pattern_ner_s=local_s,
            entities=len(merged),
            language=preprocessed.language,
            ner_model=ner_model,
        )

        return PipelineOutput(
            original_text=text,
            cleaned_text=masked_source,
            masked_text=masked_text,
            detected_spans=merged,
            masked_spans=masked_spans,
            stats=ProcessingStats(
                total_ms=total_s * 1000,
                pattern_ms=pattern_ms,
                ner_ms=ner_ms,
                local_ms=local_s * 1000,
                spans_pattern=len(pattern_spans),
                spans_ner=len(ner_spans),
                spans_total=len(merged),
                language=preprocessed.language,
                ner_model=ner_model,
                # the slowest patterns of this request (PATTERN_STATS_TOP_N) (observability; a pattern is never skipped for being slow)
                pattern_ms_top=[{"entity_id": e, "pattern_index": i, "ms": round(ms, 2)}
                                for e, i, ms in sorted(timings or [], key=lambda t: -t[2])[:self._config.pattern_stats_top_n]],
            ),
        )

    async def process_batch(
        self, texts: list[str], max_concurrency: int | None = None
    ) -> list[PipelineOutput]:
        await self._ensure_initialized()
        semaphore = asyncio.Semaphore(max_concurrency or self._config.batch_max_concurrency)

        async def _bounded(text: str) -> PipelineOutput:
            async with semaphore:
                return await self.process(text)

        return await asyncio.gather(*[_bounded(t) for t in texts])

    def process_sync(self, text: str) -> PipelineOutput:
        return asyncio.run(self.process(text))
