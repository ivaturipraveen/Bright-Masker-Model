"""P1 of the span-merger redesign (BM-036): honest inputs to the merger.

1. Every span records which detector produced it (regex / presidio / gliner).
2. Presidio results from a model-based recognizer (spaCy NER) are source="ner", not "pattern" (RC5).
3. Trimming a multi-line span keeps every other field (RC: provenance lost, BM-045).
4. The context-keyword match respects word boundaries on both sides (BM-039).
Written test-first; see changelog 2026-12-09.
"""
import os
import sys
from types import SimpleNamespace

import pytest

from config import AppConfig, Config
from models.schemas import DetectedSpan
from pipeline.ner_layer import NerLayer
from pipeline.orchestrator import _trim_multiline_spans
from pipeline.pattern_layer import PatternLayer
from pipeline.span_merger import SpanMerger, _ctx_hit

CFG = AppConfig()


def _span(text="x", start=0, **kw):
    base = dict(text=text, start=start, end=start + len(text), entity_id="person_name", display_name="Person",
                confidence=0.9, source="ner", match_length=len(text))
    base.update(kw)
    return DetectedSpan(**base)


# ---- 1. detector provenance ---------------------------------------------------------------------------
def test_detector_defaults_to_empty_and_accepts_the_three_detectors():
    assert _span().detector == ""
    for d in ("regex", "presidio", "gliner"):
        assert _span(detector=d).detector == d


def test_detector_rejects_unknown_values():
    with pytest.raises(ValueError):
        _span(detector="llm")


def test_regex_patterns_tag_detector_regex():
    layer = PatternLayer.__new__(PatternLayer)
    layer._config = CFG
    spans = layer._run_custom_patterns("Write to jane.doe@example.com today")
    assert spans and all(s.detector == "regex" and s.source == "pattern" for s in spans)


def _ner_layer(results):
    layer = NerLayer(CFG)
    layer._model = SimpleNamespace(predict_entities=lambda chunk, labels, threshold: results)
    layer._device, layer._pool = "cpu", None
    layer._build_labels()          # label groups are normally built when the model loads
    return layer


def test_gliner_spans_tag_detector_gliner():
    label = next(iter(CFG.gliner_label_to_entity_id))
    layer = _ner_layer([{"text": "Maria Gonzalez", "start": 0, "end": 14, "label": label, "score": 0.99}])
    spans = layer._predict_chunk("Maria Gonzalez called.", 0)
    assert spans and all(s.detector == "gliner" and s.source == "ner" for s in spans)


def test_rescanned_name_spans_tag_detector_gliner():
    text = "Agents: Kevin Brown, Hope Rivera, Wei Chen."
    layer = _ner_layer([{"text": "Hope Rivera", "start": 0, "end": 11,
                         "label": next(l for l, e in CFG.gliner_label_to_entity_id.items() if e == "person_name"),
                         "score": 0.9}])
    swallow = _span("Kevin Brown, Hope Rivera", text.index("Kevin"))
    presidio = [_span("Hope Rivera", text.index("Hope"), source="pattern", detector="presidio")]
    out = layer._rescan_name_lists(text, [swallow], presidio, None)
    assert out and all(s.detector == "gliner" for s in out)


# ---- 2. Presidio source by recognizer type ------------------------------------------------------------
class _FakeAnalyzer:
    def __init__(self, results):
        self._results = results

    def analyze(self, text, language, entities=None):   # the real Presidio takes `entities` (only the mapped types run)
        return self._results


def _result(entity_type, start, end, score, recognizer_id):
    from presidio_analyzer import RecognizerResult
    md = {} if recognizer_id is None else {RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: recognizer_id}
    return RecognizerResult(entity_type=entity_type, start=start, end=end, score=score, recognition_metadata=md)


def _presidio_layer(results, model_ids):
    layer = PatternLayer.__new__(PatternLayer)
    layer._config = CFG
    layer._analyzer = _FakeAnalyzer(results)
    layer._model_recognizer_ids = frozenset(model_ids)
    return layer


def test_model_based_presidio_result_is_ner_and_rule_based_is_pattern():
    text = "Maria Gonzalez wrote to jane@example.com"
    layer = _presidio_layer([_result("PERSON", 0, 14, 0.85, "spacy-1"),
                             _result("EMAIL_ADDRESS", 24, 40, 1.0, "email-1")], {"spacy-1"})
    got = {s.entity_id: s for s in layer._run_presidio(text, "en")}
    assert got["person_name"].source == "ner" and got["person_name"].detector == "presidio"
    assert got["email_address"].source == "pattern" and got["email_address"].detector == "presidio"


def test_unknown_recognizer_keeps_the_legacy_pattern_source():
    layer = _presidio_layer([_result("EMAIL_ADDRESS", 0, 16, 1.0, None),
                             _result("PERSON", 20, 34, 0.9, "never-seen")], {"spacy-1"})
    out = layer._run_presidio("jane@example.com  Maria Gonzalez", "en")
    assert out and all(s.source == "pattern" and s.detector == "presidio" for s in out)


def test_model_recognizer_ids_come_from_the_registry_by_class_name():
    from presidio_analyzer import RecognizerRegistry
    reg = RecognizerRegistry()
    reg.load_predefined_recognizers()
    ids = PatternLayer._model_recognizer_ids_from(reg, {"SpacyRecognizer", "StanzaRecognizer"})
    by_id = {r.id: type(r).__name__ for r in reg.recognizers}
    assert ids and all(by_id[i] in {"SpacyRecognizer", "StanzaRecognizer"} for i in ids)
    assert "SpacyRecognizer" in {by_id[i] for i in ids}
    assert not ids & {r.id for r in reg.recognizers if type(r).__name__ in ("EmailRecognizer", "CreditCardRecognizer", "PhoneRecognizer")}


def test_model_recognizer_names_are_configurable(monkeypatch):
    # Off by default: flipping spaCy results to source=ner lowered validation_v2 correct-label recall (BM-077)
    # until the evidence-tier merge no longer trusts GLiNER's saturated scores. Opt in with the env var.
    monkeypatch.delenv("PRESIDIO_MODEL_RECOGNIZERS", raising=False)
    assert Config().presidio_model_recognizers == frozenset()
    monkeypatch.setenv("PRESIDIO_MODEL_RECOGNIZERS", "FooRecognizer, BarRecognizer")
    assert Config().presidio_model_recognizers == frozenset({"FooRecognizer", "BarRecognizer"})
    assert Config(presidio_model_recognizers="Only").presidio_model_recognizers == frozenset({"Only"})


def test_presidio_spacy_span_no_longer_beats_a_gliner_span_of_another_entity():
    """RC5: a spaCy ORG/LOCATION result tagged 'pattern' used to outrank GLiNER on source alone."""
    text = "Contact Lakeshore Medical about the claim."
    spacy_org = _span("Lakeshore Medical", 8, entity_id="organization_name", confidence=0.85, source="ner", detector="presidio")
    gliner_h = _span("Lakeshore Medical", 8, entity_id="hospital_name", confidence=0.99, source="ner", detector="gliner")
    out = SpanMerger().merge_all([spacy_org, gliner_h], CFG.entities_by_id, text)
    assert [s.entity_id for s in out] == ["hospital_name"]


# ---- 3. trim keeps every field ------------------------------------------------------------------------
def test_trim_multiline_keeps_all_other_fields():
    s = _span("4111 1111\n1111 1111", 5, entity_id="credit_card_number", source="pattern", detector="regex",
              confidence=0.77, match_length=33, context="card ctx")
    (out,) = _trim_multiline_spans([s], frozenset({"credit_card_number"}))
    assert out.text == "4111 1111" and out.end == out.start + 9
    assert (out.detector, out.source, out.confidence, out.match_length, out.context, out.display_name) == \
           ("regex", "pattern", 0.77, 33, "card ctx", "Person")


def test_trim_multiline_drops_tiny_remainders_and_leaves_others_alone():
    keep = _span("no newline here", 0)
    tiny = _span("a\nlong tail", 20, entity_id="credit_card_number")
    other = _span("x\ny", 40, entity_id="street_address")
    out = _trim_multiline_spans([keep, tiny, other], frozenset({"credit_card_number"}))
    assert [s.text for s in out] == ["no newline here", "x\ny"]


# ---- 4. context keywords use word boundaries ---------------------------------------------------------
def _hit(word, window):
    s = _span("12345", window.index("12345"))
    return _ctx_hit(s, [word], window)


@pytest.mark.parametrize("word,window,expected", [
    ("id", "ID: 12345", True),
    ("id", "the idea 12345", False),            # keyword is only a prefix of a longer word
    ("id", "valid 12345", False),               # keyword is only a suffix of a longer word
    ("ssn", "SSN 12345", True),
    ("ssn", "ssns 12345", False),
    ("no.", "Ref No. 12345", True),             # keyword ending in punctuation still matches
    ("mrn", "patient MRN-12345", True),         # hyphen separates words
    ("member id", "Member ID 12345", True),     # multi-word keyword
    ("case", "showcase 12345", False),
    ("case", "Case 12345", True),
    ("ünï", "ünï 12345", True),                 # unicode word characters
    ("ünï", "ünïx 12345", False),
])
def test_ctx_hit_respects_word_boundaries(word, window, expected):
    assert _hit(word, window) is expected


def test_ctx_hit_empty_inputs_are_false():
    s = _span("12345", 0)
    assert not _ctx_hit(s, [], "12345") and not _ctx_hit(s, ["id"], "")


# ---- PatternLayer wiring ----------------------------------------------------------------------------
def test_init_collects_model_recognizer_ids_from_the_built_analyzer(monkeypatch):
    from presidio_analyzer import RecognizerRegistry
    reg = RecognizerRegistry()
    reg.load_predefined_recognizers()
    monkeypatch.setattr(PatternLayer, "_build_analyzer", lambda self: SimpleNamespace(registry=reg))
    layer = PatternLayer(CFG)
    cfg = AppConfig(settings=Config(presidio_model_recognizers="SpacyRecognizer"))
    layer = PatternLayer(cfg)
    assert layer._model_recognizer_ids and layer._model_recognizer_ids == \
        PatternLayer._model_recognizer_ids_from(reg, {"SpacyRecognizer"})


def test_init_without_an_analyzer_has_no_model_recognizers(monkeypatch):
    monkeypatch.setattr(PatternLayer, "_build_analyzer", lambda self: None)
    assert PatternLayer(CFG)._model_recognizer_ids == frozenset()
