"""Fixes for the 11 Dec /code-review findings: each test failed before its fix (red first)."""
import asyncio
import os
import sys

import pytest
import yaml

from config import AppConfig
from exceptions import ConfigValidationError, LayerInitError
from models.schemas import DetectedSpan
from pipeline.ner_layer import NerLayer
from pipeline.span_merger import SpanMerger, _ctx_hit
from pipeline.validators import VALIDATORS

CFG = AppConfig()
E = CFG.entities_by_id
M = SpanMerger()


def sp(value, text, entity, detector="regex", source="pattern", conf=1.0, ml=None):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity, display_name=entity,
                        confidence=conf, source=source, match_length=ml or len(value), detector=detector)


# ---- 1. phone shape: extensions and 00-prefixed international numbers are still phone numbers ---------------------
@pytest.mark.parametrize("value", ["555-123-4567 x123", "555-123-4567 ext. 12", "(415) 555-0184 ext 7",
                                   "0044 20 7946 0958", "00 49 30 901820"])
def test_phone_shape_accepts_extensions_and_double_zero_international(value):
    assert VALIDATORS["phone_shape"](value) is True


@pytest.mark.parametrize("value", ["1787765862384", "17515968510920", "123456"])
def test_phone_shape_still_rejects_timestamps_and_short_runs(value):
    assert VALIDATORS["phone_shape"](value) is False


def test_phone_with_extension_and_no_keyword_is_not_dropped():
    t = "Values 555-123-4567 x123 listed."
    out = [(s.text, s.entity_id) for s in M.merge_all([sp("555-123-4567 x123", t, "phone_number")], E, t)]
    assert out == [("555-123-4567 x123", "phone_number")]


# ---- 2. context words: whole words, but punctuation-ending keywords ('ss#') need no right boundary and the listed
#         inflections ('telephone', 'called') match ------
@pytest.mark.parametrize("text,value", [("Telephone 5551234567 here", "5551234567"), ("Called 5551234567 twice", "5551234567"),
                                        ("ss#123456789 filed", "123456789")])
def test_evidence_context_matches_listed_inflections_and_punctuation_keywords(text, value):
    s = sp(value, text, "phone_number")
    words = E["phone_number"].evidence.context if "ss#" not in text else E["ssn"].evidence.context
    assert _ctx_hit(s, words, text) is True


def test_context_is_not_a_substring_match():
    t = "The cardigan owner Aoife O'Brien called."
    s = sp("Aoife O'Brien", t, "card_holder_name", "gliner", "ner", 0.99)
    assert _ctx_hit(s, E["card_holder_name"].requires_context, t) is False


# ---- 4. a new winner keeps the displaced extents of its slot ON PURPOSE (review finding called it drift) ----------
def test_a_new_winner_still_covers_what_the_slot_displaced():
    """L(10-30) loses to W(12-20); X(18-40) then beats W. L's text must stay masked: X grows to (10, 40). Resetting the
    list (the review's suggestion) left real names unmasked on validation_v3 (unmasked characters 0.28% -> 0.62%)."""
    t = "x" * 60
    mk = lambda a, b, c: DetectedSpan(text=t[a:b], start=a, end=b, entity_id="person_name", display_name="p",
                                      confidence=c, source="ner", match_length=b - a, detector="gliner")
    m = SpanMerger()
    m._pick_winner = lambda a, b, cfgs, text: a if a.confidence >= b.confidence else b      # deterministic duels
    out = m._resolve_overlaps([mk(10, 30, 0.5), mk(12, 20, 0.7), mk(18, 40, 0.9)], E, t)
    assert [(s.start, s.end) for s in out] == [(10, 40)]


# ---- 6. config: a context gate must be complete and its fallback must survive the filters ------------------------
def _yaml_with(tmp_path, entity_id, **changes):
    data = yaml.safe_load(open(CFG._settings.entities_config_path, encoding="utf-8"))
    for ent in data["entities"]:
        if ent["id"] == entity_id:
            ent.update(changes)
    p = tmp_path / "e.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_requires_context_without_a_fallback_fails_at_load(tmp_path):
    with pytest.raises(ConfigValidationError):
        AppConfig(entities_config_path=_yaml_with(tmp_path, "card_holder_name", fallback_entity=None))


def test_fallback_that_is_disabled_fails_at_load(tmp_path):
    with pytest.raises(ConfigValidationError):
        AppConfig(entities_config_path=_yaml_with(tmp_path, "person_name", enabled=False))


# ---- 7. warmup failure stops startup (fail fast), on CUDA and on CPU ---------------------------------------------
class _Broken:
    def predict_entities(self, *a, **k):
        raise RuntimeError("boom")


def test_cuda_warmup_failure_fails_startup():
    layer = NerLayer(CFG)
    layer._model, layer._device, layer._flat_labels = _Broken(), "cuda", ["person_name"]
    with pytest.raises(LayerInitError):
        layer._warmup()


def test_cpu_warmup_failure_fails_startup():
    from concurrent.futures import ThreadPoolExecutor
    layer = NerLayer(CFG)
    layer._model, layer._device, layer._label_groups = _Broken(), "cpu", [["person_name"]]
    layer._pool = ThreadPoolExecutor(max_workers=1)
    with pytest.raises(LayerInitError):
        layer._warmup()


# ---- 8. a multi-word name in all caps or all lowercase is name-shaped (a lone Presidio span must not unmask it) ----
@pytest.mark.parametrize("value,ok", [("JOHN SMITH", True), ("acme corp", True), ("Northwind Holdings", True), ("Siu", True),
                                      ("INFO", False), ("DEA", False), ("ok", False), ("card_on_file", False),
                                      ("log level", True), ("A B", False), ("12 34", False)])
def test_proper_name_shape_v2(value, ok):
    assert VALIDATORS["proper_name_shape"](value) is ok
