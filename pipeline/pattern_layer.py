from __future__ import annotations

import asyncio
import contextvars
import functools
import re
import threading
import time
from typing import Optional

from utils.pattern_lint import value_max_width
from config import AppConfig
from exceptions import LayerFailureError
from models.schemas import DetectedSpan
from utils.logger import get_logger

log = get_logger(__name__)

# One list per request, set by the orchestrator: (entity_id, pattern_index, ms) of every pattern run. The list object (not a copy)
# travels into the worker threads, so a request only ever sees its own timings. Observability only: nothing here skips or kills a pattern.
pattern_timings: contextvars.ContextVar[list | None] = contextvars.ContextVar("pattern_timings", default=None)


@functools.lru_cache(maxsize=None)
def _compiled(pattern_str: str, case_sensitive: bool = False) -> "re.Pattern[str]":
    # re's own cache holds 512 patterns; the yaml has ~700, so without this every
    # request recompiled all of them (~70 ms). The yaml is validated at load, so an invalid
    # pattern stops the start (config.PatternSpec); nothing is skipped at request time.
    return re.compile(pattern_str, re.MULTILINE if case_sensitive else re.IGNORECASE | re.MULTILINE)


class PatternLayer:
    # Process-wide counters for /health (slow patterns); incremented from worker threads, so under a lock.
    _counter_lock = threading.Lock()
    presidio_errors_total = 0
    slow_pattern_total = 0
    bound_hit_total = 0

    @classmethod
    def _count(cls, name: str) -> None:
        with cls._counter_lock:
            setattr(cls, name, getattr(cls, name) + 1)

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        # Compile every pattern now: a bad pattern stops the start; nothing is skipped at request time.
        default_case = config.global_config.pattern_case
        for entity in config.entities:
            for spec in entity.patterns:
                _compiled(spec.regex, (spec.case or default_case) == "sensitive")
        self._analyzer = self._build_analyzer()
        _ = (self._value_max, self._stop_words)      # build once at start, not on the first request
        self._model_recognizer_ids: frozenset[str] = (
            self._model_recognizer_ids_from(self._analyzer.registry, config.presidio_model_recognizers)
            if self._analyzer is not None else frozenset())

    @functools.cached_property
    def _stop_words(self) -> frozenset:
        from spacy.lang.en.stop_words import STOP_WORDS      # spaCy's own English list (a dependency already); not fitted to our data
        return frozenset(STOP_WORDS)

    @functools.cached_property
    def _value_max(self) -> dict:
        """Real longest capture of each pattern from its parsed regex (R2-4): the bound alarm compares with this, not only with the entity cap."""
        return {(e.id, i): value_max_width(spec.regex) for e in self._config.entities for i, spec in enumerate(e.patterns)}

    @staticmethod
    def _model_recognizer_ids_from(registry, class_names) -> frozenset[str]:
        """Identifiers of the registry's recognizers whose class name is a model-based one (config)."""
        return frozenset(r.id for r in registry.recognizers if type(r).__name__ in class_names)

    def _build_analyzer(self):
        from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        if not self._config.presidio_entity_map:
            return None

        nlp_config = {
            "nlp_engine_name": self._config.presidio_nlp_engine,
            "models": [
                {
                    "lang_code": self._config.presidio_language,
                    "model_name": self._config.spacy_model_name,
                }
            ],
        }
        provider = NlpEngineProvider(nlp_configuration=nlp_config)
        nlp_engine = provider.create_engine()

        # Load all recognizers so context-based confidence boosting works.
        # Results are filtered to config entity types in _run_presidio().
        registry = RecognizerRegistry()
        registry.load_predefined_recognizers()

        return AnalyzerEngine(nlp_engine=nlp_engine, registry=registry)

    def _run_presidio(self, text: str, language: str, entity_ids: Optional[frozenset[str]] = None) -> list[DetectedSpan]:
        if self._analyzer is None:
            return []

        # Only the recognizers whose entity the request needs. None = all. An empty list must NOT reach Presidio: it reads [] as "all".
        allowed_types = {t for t, eid in self._config.presidio_entity_map.items() if entity_ids is None or eid in entity_ids}
        if not allowed_types:
            return []
        lang = language if language == self._config.presidio_language else self._config.presidio_language

        try:
            results = self._analyzer.analyze(text=text, language=lang, entities=sorted(allowed_types))   # only the recognizers whose results are used
        except Exception as exc:
            # Fail closed: an empty list would read as "Presidio found nothing" and the text would go out unmasked.
            self._count("presidio_errors_total")
            log.error("presidio_analysis_failed", error=str(exc)[:200], error_type=type(exc).__name__)
            raise LayerFailureError(f"presidio failed: {type(exc).__name__}") from exc

        from presidio_analyzer import RecognizerResult
        spans: list[DetectedSpan] = []
        for result in results:
            if result.score < self._config.presidio_min_score:
                continue
            if result.entity_type not in allowed_types:
                continue
            entity_id = self._config.presidio_entity_map.get(result.entity_type)
            if not entity_id:
                continue
            entity_cfg = self._config.entities_by_id.get(entity_id)
            if not entity_cfg:
                continue
            spans.append(
                DetectedSpan(
                    text=text[result.start : result.end],
                    start=result.start,
                    end=result.end,
                    entity_id=entity_id,
                    display_name=entity_cfg.display_name,
                    confidence=float(result.score),
                    # A model-based recognizer (spaCy NER) is NER evidence; an unknown or missing
                    # recognizer id keeps the legacy "pattern" so behaviour never changes silently.
                    source="ner" if (result.recognition_metadata or {}).get(
                        RecognizerResult.RECOGNIZER_IDENTIFIER_KEY) in self._model_recognizer_ids else "pattern",
                    # Presidio doesn't expose match width separately; treat
                    # it as having no extra keyword anchor beyond the value.
                    match_length=result.end - result.start,
                    detector="presidio",
                )
            )
        return spans

    def _run_custom_patterns(self, text: str, entity_ids: Optional[frozenset[str]] = None) -> list[DetectedSpan]:
        spans: list[DetectedSpan] = []
        default_case = self._config.global_config.pattern_case
        warn_ms = self._config.pattern_slow_warn_ms
        timings = pattern_timings.get()
        default_max = self._config.global_config.default_max_value_chars
        prose = self._config.global_config.prose_punctuation
        for entity in self._config.entities:
            if not entity.patterns or (entity_ids is not None and entity.id not in entity_ids):
                continue
            entity_cfg = self._config.entities_by_id.get(entity.id)
            if not entity_cfg:
                continue
            max_value = entity.max_value_chars or default_max
            for index, spec in enumerate(entity.patterns):
                case = spec.case or default_case
                t0 = time.perf_counter()
                for m in _compiled(spec.regex, case == "sensitive").finditer(text):
                    if m.lastindex and m.lastindex >= 1:
                        start, end = m.start(1), m.end(1)
                        value = m.group(1)
                    else:
                        start, end = m.start(), m.end()
                        value = m.group()
                    if not value:
                        continue
                    if not spec.value_ok(value, prose, self._stop_words):
                        continue
                    cap = min(spec.max_value_chars or max_value, self._value_max[(entity.id, index)])
                    if len(value) >= cap and end < len(text) and not text[end].isspace():
                        # The bounded repeat stopped here: the tail of a longer value may be left visible. Never silent.
                        self._count("bound_hit_total")
                        log.error("value_at_bound", entity_id=entity.id, pattern_index=index, value_chars=len(value), max_value_chars=cap)
                    # match_length records the FULL match (m.start..m.end)
                    # — when the pattern is keyword-anchored
                    # ("Insurance Policy: A12345678"), the full match
                    # is wider than the captured value. The span merger
                    # uses this width as a specificity tiebreaker so
                    # keyword-anchored patterns dominate bare-format
                    # patterns that happen to capture the same value.
                    full_width = m.end() - m.start()
                    spans.append(DetectedSpan(
                        text=value,
                        start=start,
                        end=end,
                        entity_id=entity.id,
                        display_name=entity_cfg.display_name,
                        confidence=1.0,
                        source="pattern",
                        match_length=full_width,
                        detector="regex",
                    ))
                ms = (time.perf_counter() - t0) * 1000
                if timings is not None:
                    timings.append((entity.id, index, ms))
                if ms > warn_ms:
                    self._count("slow_pattern_total")
                    log.warning("slow_pattern", entity_id=entity.id, pattern_index=index, ms=round(ms), chars=len(text), warn_ms=warn_ms)
        return spans

    def _combine(self, presidio: list[DetectedSpan], custom: list[DetectedSpan]) -> list[DetectedSpan]:
        all_spans = presidio + custom

        by_entity: dict[str, list[str]] = {}
        for s in all_spans:
            by_entity.setdefault(s.entity_id, []).append(s.text)

        log.debug("step_2a_pattern_done",
                 presidio_spans=len(presidio),
                 custom_spans=len(custom),
                 total=len(all_spans),
                 by_entity={k: len(v) for k, v in sorted(by_entity.items())},
                 detail=[{"entity": s.entity_id, "text": s.text, "source": s.source}
                         for s in sorted(all_spans, key=lambda x: x.start)])
        return all_spans

    async def analyze(self, text: str, language: str, entity_ids: Optional[frozenset[str]] = None,
                      use_presidio: bool = True) -> list[DetectedSpan]:
        """`entity_ids` = the entities to run for (AppConfig.detection_ids); the result equals the full run filtered to them (tested). None = all.
        `use_presidio=False` runs the regexes only (the proposed design)."""
        if not use_presidio:
            return self._combine([], await asyncio.to_thread(self._run_custom_patterns, text, entity_ids))
        # Both detectors run on the event loop's shared thread pool (to_thread copies the request's context, so the timing list reaches them);
        # no pool is created per request.
        presidio, custom = await asyncio.gather(
            asyncio.to_thread(self._run_presidio, text, language, entity_ids),
            asyncio.to_thread(self._run_custom_patterns, text, entity_ids))
        return self._combine(presidio, custom)
