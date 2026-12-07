"""Unit tests for evidence-based span merging and per-label GLiNER thresholds."""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Testing"))

from calibrate_ner_thresholds import pick
from config import AppConfig, Config
from models.schemas import DetectedSpan
from pipeline import validators as v
from pipeline.ner_layer import NerLayer
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
ECFG = CFG.entities_by_id
M = SpanMerger()


def span(text, full, entity_id, source="pattern", conf=1.0, ml=None):
    start = full.index(text)
    return DetectedSpan(text=text, start=start, end=start + len(text), entity_id=entity_id,
                        display_name=entity_id, confidence=conf, source=source,
                        match_length=ml or len(text))


def winner(spans, text):
    return {s.entity_id for s in M.merge_all(spans, ECFG, text)}


def test_ner_mrn_beats_unanchored_transaction_id():
    t = "The patient's reference number is 12345678."
    assert winner([span("12345678", t, "transaction_id"),
                   span("12345678", t, "medical_record_number", "ner", 0.99)], t) == {"medical_record_number"}


def test_anchored_transaction_id_wins():
    t = "Transaction ID 12345678 for the patient"
    assert winner([span("12345678", t, "transaction_id", ml=len("Transaction ID 12345678")),
                   span("12345678", t, "medical_record_number", "ner", 0.99)], t) == {"transaction_id"}


def test_no_patient_context_keeps_pattern():
    t = "The reference number is 12345678."
    assert winner([span("12345678", t, "transaction_id"),
                   span("12345678", t, "medical_record_number", "ner", 0.99)], t) == {"transaction_id"}


def test_luhn_card_beats_mrn():
    t = "Patient card 4111111111111111 on file"
    assert winner([span("4111111111111111", t, "credit_card_number"),
                   span("4111111111111111", t, "medical_record_number", "ner", 0.99)], t) == {"credit_card_number"}


def test_non_luhn_card_with_context_beats_mrn():
    t = "Patient paid with card 4111-2222-3333-0002"
    assert winner([span("4111-2222-3333-0002", t, "credit_card_number"),
                   span("4111-2222-3333-0002", t, "medical_record_number", "ner", 0.99)], t) == {"credit_card_number"}


def test_bare_ssn_loses_anchored_ssn_wins():
    t = "Patient record 123456789 updated"
    assert winner([span("123456789", t, "ssn"),
                   span("123456789", t, "medical_record_number", "ner", 0.99)], t) == {"medical_record_number"}
    t = "SSN: 123456789"
    assert winner([span("123456789", t, "ssn", ml=len(t)),
                   span("123456789", t, "medical_record_number", "ner", 0.99)], t) == {"ssn"}


def test_physician_beats_presidio_person():
    t = "Seen by Dr. Robert Hayes today"
    assert winner([span("Robert Hayes", t, "person_name", conf=0.85),
                   span("Dr. Robert Hayes", t, "physician_name", "ner", 0.8)], t) == {"physician_name"}


def test_unannotated_types_pattern_wins():
    t = "The patient lives at 12345678."
    assert winner([span("12345678", t, "zipcode"),
                   span("12345678", t, "employee_id", "ner", 0.99)], t) == {"zipcode"}


def test_no_text_keeps_pattern():
    t = "The patient's reference number is 12345678."
    a, b = span("12345678", t, "transaction_id"), span("12345678", t, "medical_record_number", "ner", 0.99)
    assert M.resolve_overlaps([a, b], ECFG)[0].entity_id == "transaction_id"
    assert M.merge([a, b], 0.5, ECFG)[0][0].entity_id == "transaction_id"


def test_validators():
    assert v.luhn("4111 1111 1111 1111") and not v.luhn("4111-2222-3333-0002")
    assert v.phone("(312) 555-0001") and not v.phone("12345678")
    assert v.ssn("078-05-1120") and not v.ssn("666-12-3456")
    assert v.mrn("MRN-550001") and not v.mrn("01/14/1982")
    assert v.case_number("2026-CR-001") and v.case_number("1:24-cv-01234") and not v.case_number("hello")
    assert v.email("a.b+c@x.co") and not v.email("a@b")


def test_thresholds_from_json(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"labels": {"medical_record_number": {"threshold": 0.6, "contest": 0.7}}}))
    c = AppConfig(settings=Config(ner_thresholds_path=str(f)))
    assert c.gliner_threshold_for("medical_record_number") == 0.6
    assert c.gliner_threshold_for("email_address") == c.gliner_threshold
    assert c.entities_by_id["medical_record_number"].evidence.ner_min_score == 0.7
    assert c.gliner_floor == min(0.6, c.gliner_threshold)
    off = AppConfig(settings=Config(ner_thresholds_path=""))
    assert off.gliner_threshold_for("medical_record_number") == off.gliner_threshold
    assert off.gliner_floor == off.gliner_threshold


def test_predict_chunk_applies_label_threshold(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"labels": {"medical_record_number": {"threshold": 0.6}}}))
    c = AppConfig(settings=Config(ner_thresholds_path=str(f)))
    lab = next(k for k, e in c.gliner_label_to_entity_id.items() if e == "medical_record_number")
    layer = NerLayer(c)
    layer._device, layer._pool, layer._label_groups = "cpu", None, [[lab]]
    scores = {"v": 0.5}
    layer._model = SimpleNamespace(predict_entities=lambda chunk, labels, threshold: [
        {"text": "MRN-1234", "start": 0, "end": 8, "label": lab, "score": scores["v"]}])
    assert layer._predict_chunk("MRN-1234", 0) == []
    scores["v"] = 0.7
    assert len(layer._predict_chunk("MRN-1234", 0)) == 1


def test_calibration_pick():
    preds = [(0.9, True)] * 5 + [(0.5, True)] * 5 + [(0.2, False)] * 5
    r = pick(preds, 10, 0.10, 5, 0.9)
    assert r["threshold"] == 0.25 and r["f1"] == 1.0 and r["contest"] == 0.25  # ties go low
    assert pick(preds, 4, 0.10, 5, 0.9) is None  # support < min
    assert pick([(0.9, False)], 10, 0.10, 5, 0.9) is None  # f1 == 0
