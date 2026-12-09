from __future__ import annotations

import asyncio
import functools
import re

from config import AppConfig
from models.schemas import DetectedSpan
from utils.logger import get_logger

log = get_logger(__name__)


@functools.lru_cache(maxsize=None)
def _compiled(pattern_str: str) -> "re.Pattern[str]":
    # re's own cache holds 512 patterns; the yaml has ~700, so without this every
    # request recompiled all of them (~70 ms). An invalid pattern raises re.error
    # (not cached) and is logged by the caller, as before.
    return re.compile(pattern_str, re.IGNORECASE | re.MULTILINE)


class PatternLayer:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._analyzer = self._build_analyzer()
        self._model_recognizer_ids: frozenset[str] = (
            self._model_recognizer_ids_from(self._analyzer.registry, config.presidio_model_recognizers)
            if self._analyzer is not None else frozenset())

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

    def _run_presidio(self, text: str, language: str) -> list[DetectedSpan]:
        if self._analyzer is None:
            return []

        allowed_types = set(self._config.presidio_entity_map.keys())
        lang = language if language == self._config.presidio_language else self._config.presidio_language

        try:
            results = self._analyzer.analyze(text=text, language=lang)
        except Exception as exc:
            log.warning("presidio_analysis_failed", error=str(exc))
            return []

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

    def _run_custom_patterns(self, text: str) -> list[DetectedSpan]:
        spans: list[DetectedSpan] = []
        for entity in self._config.entities:
            if not entity.patterns:
                continue
            entity_cfg = self._config.entities_by_id.get(entity.id)
            if not entity_cfg:
                continue
            for pattern_str in entity.patterns:
                try:
                    for m in _compiled(pattern_str).finditer(text):
                        if m.lastindex and m.lastindex >= 1:
                            start, end = m.start(1), m.end(1)
                            value = m.group(1)
                        else:
                            start, end = m.start(), m.end()
                            value = m.group()
                        if not value:
                            continue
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
                except re.error as exc:
                    log.warning("custom_pattern_error",
                                entity_id=entity.id,
                                pattern=pattern_str[:60],
                                error=str(exc))
        return spans

    def _run_all(self, text: str, language: str) -> list[DetectedSpan]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_presidio = pool.submit(self._run_presidio, text, language)
            f_custom = pool.submit(self._run_custom_patterns, text)
            presidio = f_presidio.result()
            custom = f_custom.result()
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

    async def analyze(self, text: str, language: str) -> list[DetectedSpan]:
        return await asyncio.to_thread(self._run_all, text, language)
