"""Evidence-tier merge, step 1 (BM-036): independent detectors that agree on a label outvote a single detector.
Written test-first. Replay evidence: masker-eval changelog 2026-12-10 (prototype repo_p2b)."""
import itertools
import os
import random
import sys
import time

import pytest

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
E = CFG.entities_by_id
M = SpanMerger()


def sp(text, full, entity_id, det, conf=0.99, source=None, ml=None, occurrence=0):
    start = -1
    for _ in range(occurrence + 1):
        start = full.index(text, start + 1)
    src = source or ("pattern" if det == "regex" else "ner")
    return DetectedSpan(text=text, start=start, end=start + len(text), entity_id=entity_id, display_name=entity_id,
                        confidence=conf, source=src, match_length=ml or len(text), detector=det)


def final(spans, text):
    return sorted((s.text, s.entity_id) for s in M.merge_all(spans, E, text))


# ---- the rule --------------------------------------------------------------------------------------
def test_two_detectors_agreeing_beat_one_saturated_label():
    t = "Contact Olivia Ceylan about the account."
    spans = [sp("Olivia Ceylan", t, "person_name", "presidio", 0.85),
             sp("Olivia Ceylan", t, "person_name", "gliner", 1.0),
             sp("Olivia Ceylan", t, "phone_number", "gliner", 1.0)]
    assert final(spans, t) == [("Olivia Ceylan", "person_name")]


def test_agreement_does_not_depend_on_input_order():
    t = "Contact Olivia Ceylan about the account."
    spans = [sp("Olivia Ceylan", t, "person_name", "presidio", 0.85),
             sp("Olivia Ceylan", t, "person_name", "gliner", 1.0),
             sp("Olivia Ceylan", t, "phone_number", "gliner", 1.0)]
    results = {tuple(final(list(p), t)) for p in itertools.permutations(spans)}
    assert results == {(("Olivia Ceylan", "person_name"),)}


def test_a_keyword_anchored_regex_is_not_outvoted():
    t = "Insurance Policy Number: A12345678 on file"
    anchored = sp("A12345678", t, "insurance_policy_number", "regex", 1.0, ml=len("Insurance Policy Number: A12345678"))
    others = [sp("A12345678", t, "passport_number", "presidio", 0.9, source="pattern"),
              sp("A12345678", t, "passport_number", "gliner", 0.99)]
    assert final([anchored] + others, t) == [("A12345678", "insurance_policy_number")]


def test_equal_support_falls_through_to_the_old_rules():
    t = "Value 1234567890 here"
    a = sp("1234567890", t, "bank_account_number", "regex", 1.0)
    b = sp("1234567890", t, "phone_number", "gliner", 0.99)
    legacy = {s.entity_id for s in M._resolve_overlaps(M._remove_exact_duplicates([a, b]), E, t)}
    assert {e for _, e in final([a, b], t)} == legacy


def test_support_counts_distinct_detectors_not_spans():
    t = "Maria Gonzalez wrote."
    dup = [sp("Maria Gonzalez", t, "person_name", "gliner", 0.9), sp("Maria Gonzalez", t, "person_name", "gliner", 0.95)]
    rival = [sp("Maria Gonzalez", t, "us_state", "presidio", 0.9), sp("Maria Gonzalez", t, "us_state", "gliner", 0.8)]
    out = M._add_support(dup + rival, E, t)
    sup = {(s.entity_id, s.detector): s.support for s in out}
    assert sup[("person_name", "gliner")] == 1 and sup[("us_state", "gliner")] == 2


def test_unknown_detector_counts_by_source_and_never_crashes():
    t = "Maria Gonzalez wrote."
    a = DetectedSpan(text="Maria Gonzalez", start=0, end=14, entity_id="person_name", display_name="p",
                     confidence=0.9, source="ner", match_length=14)
    assert final([a], t) == [("Maria Gonzalez", "person_name")]


def test_support_is_not_part_of_the_api_output():
    s = sp("Maria", "Maria x", "person_name", "gliner")
    assert "support" not in s.model_copy(update={"support": 3}).model_dump()


# ---- context vote ---------------------------------------------------------------------------------
def test_context_vote_lets_card_holder_beat_an_agreeing_person_pair():
    t = "Cardholder: Maria Gonzalez, card ending 4242."
    spans = [sp("Maria Gonzalez", t, "person_name", "presidio", 0.85),
             sp("Maria Gonzalez", t, "person_name", "gliner", 1.0),
             sp("Maria Gonzalez", t, "card_holder_name", "gliner", 1.0)]
    assert final(spans, t) == [("Maria Gonzalez", "card_holder_name")]


def test_without_card_words_the_person_pair_wins():
    t = "Please ask Maria Gonzalez to call back."
    spans = [sp("Maria Gonzalez", t, "person_name", "presidio", 0.85),
             sp("Maria Gonzalez", t, "person_name", "gliner", 1.0),
             sp("Maria Gonzalez", t, "card_holder_name", "gliner", 1.0)]
    assert final(spans, t) == [("Maria Gonzalez", "person_name")]


# ---- support is exact and fast -----------------------------------------------------------------------
def _brute(spans):
    out = []
    for s in spans:
        dets = {(o.detector or o.source) for o in spans if o.entity_id == s.entity_id and o.start < s.end and s.start < o.end}
        out.append(len(dets))
    return out


def test_support_matches_the_brute_force_definition_on_random_input():
    rng = random.Random(7)
    ents = ["person_name", "phone_number", "us_state"]
    for _ in range(60):
        spans = []
        for _ in range(rng.randint(0, 25)):
            a = rng.randint(0, 60)
            b = a + rng.randint(1, 15)
            det = rng.choice(["regex", "presidio", "gliner", ""])
            spans.append(DetectedSpan(text="x" * (b - a), start=a, end=b, entity_id=rng.choice(ents), display_name="d",
                                      confidence=0.9, source="pattern" if det == "regex" else "ner", detector=det))
        got = [s.support for s in M._add_support(spans, E, "x" * 80)]
        assert got == _brute(spans)


def test_support_on_empty_input():
    assert M._add_support([], E, "") == []


def test_thousands_of_spans_merge_quickly():
    n = 6000
    text = "Anna Berg " * n
    spans = [DetectedSpan(text="Anna Berg", start=i * 10, end=i * 10 + 9, entity_id="person_name", display_name="p",
                          confidence=0.95, source="ner", match_length=9, detector="gliner") for i in range(n)]
    t0 = time.perf_counter()
    out = M.merge_all(spans, E, text)
    assert len(out) == n and time.perf_counter() - t0 < 5.0


def test_mutually_overlapping_spans_do_not_make_support_quadratic():
    n = 20000
    text = "x" * (n + 50)
    dets = ["regex", "presidio", "gliner"]
    spans = [DetectedSpan(text="x" * (n - i), start=i, end=n, entity_id="person_name", display_name="p", confidence=0.9,
                          source="ner", detector=dets[i % 3]) for i in range(n)]   # all nested, all overlapping
    t0 = time.perf_counter()
    out = M._add_support(spans, E, text)
    assert time.perf_counter() - t0 < 3.0
    assert {s.support for s in out} == {3}


def test_support_does_not_decide_between_two_spans_of_the_same_entity():
    t = "Maria Gonzalez wrote."
    hi_conf = sp("Maria Gonzalez", t, "person_name", "gliner", 0.99).model_copy(update={"support": 1})
    lo_conf = sp("Maria Gonzalez", t, "person_name", "presidio", 0.60).model_copy(update={"support": 3})
    assert M._pick_winner(hi_conf, lo_conf, E, t) is hi_conf       # old rules (confidence) still decide


def test_a_pattern_span_of_a_gated_entity_gets_no_context_vote():
    t = "Cardholder: Maria Gonzalez, card ending 4242."
    pat = sp("Maria Gonzalez", t, "card_holder_name", "regex", 1.0, source="pattern")
    (out,) = M._add_support([pat], E, t)
    assert out.support == 1

