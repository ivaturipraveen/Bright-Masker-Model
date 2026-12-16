"""Fast unit tests (no GLiNER / spaCy load) for per-request entity selection
(/mask entity_ids) and the masking fixes from the 11 Nov 2026 test report."""
import os
import re
import sys

import pytest

import app as app_mod
from config import AppConfig
from fastapi import HTTPException
from models.schemas import DetectedSpan
from pipeline.ner_layer import _NAME_LIST_RE
from pipeline.orchestrator import _relabel_order_ids, _trim_multiline_spans
from pipeline.span_merger import SpanMerger

CFG = AppConfig()


def span(text, full, entity_id, source="pattern", conf=1.0, start=None):
    start = full.index(text) if start is None else start
    return DetectedSpan(text=text, start=start, end=start + len(text), entity_id=entity_id,
                        display_name=entity_id, confidence=conf, source=source,
                        match_length=len(text))


def regex_hits(entity_id, text):
    return [m.group(1) if m.lastindex else m.group()
            for p in CFG.entities_by_id[entity_id].patterns
            for m in re.finditer(p.regex, text, re.IGNORECASE | re.MULTILINE)]


# ── entity selection (/mask text + entity_ids) ──────────────────────────────

@pytest.fixture
def selection():
    app_mod._app_config = CFG
    return lambda **kw: app_mod._resolve_entity_selection(app_mod.MaskRequest(text="x", **kw))


def test_no_selection_means_all_entities(selection):
    assert selection() is None


def test_selected_ids_are_returned(selection):
    assert selection(entity_ids=["person_name", "email_address"]) == {"person_name", "email_address"}


def test_empty_or_blank_list_masks_everything(selection):
    # fail closed: a PII service must not skip masking because of Swagger's [""] default
    assert selection(entity_ids=[""]) is None
    assert selection(entity_ids=[]) is None
    assert selection(entity_ids=["", "person_name"]) == {"person_name"}


def test_unknown_id_is_400(selection):
    with pytest.raises(HTTPException) as e:
        selection(entity_ids=["person_name", "not_an_entity"])
    assert e.value.status_code == 400 and "not_an_entity" in e.value.detail


def test_an_entity_ids_list_over_the_configured_limit_is_422(selection):
    # BM-191: the list is bounded like every other input (entity_ids_max, default 1,000); duplicates count, so a huge list of one id is refused too
    limit = CFG.entity_ids_max
    assert selection(entity_ids=["person_name"] * limit) == {"person_name"}
    with pytest.raises(HTTPException) as e:
        selection(entity_ids=["person_name"] * (limit + 1))
    assert e.value.status_code == 422 and str(limit) in e.value.detail


def test_mask_endpoint_passes_entity_ids_to_the_pipeline():
    """HTTP contract without loading models: the pipeline is faked."""
    from fastapi.testclient import TestClient

    seen = {}

    class FakePipeline:
        async def process(self, text, entity_ids=None):
            seen["entity_ids"] = entity_ids
            raise RuntimeError("stop after capturing the call")

    app_mod._app_config, app_mod._pipeline = CFG, FakePipeline()
    client = TestClient(app_mod.app, raise_server_exceptions=False)
    try:
        client.post("/mask", json={"text": "Email Jane Doe", "entity_ids": ["person_name"]})
        assert seen["entity_ids"] == {"person_name"}
        client.post("/mask", json={"text": "Email Jane Doe"})
        assert seen["entity_ids"] is None
        r = client.post("/mask", json={"text": "Email Jane Doe", "entity_ids": ["bogus"]})
        assert r.status_code == 400
    finally:
        app_mod._pipeline = None


# ── regex fixes (entities_config.yaml) ──────────────────────────────────────

def test_city_no_longer_matches_inside_words():
    t = "Kevin Brown paid with card. Where is my order? Order ID 1. The approval was refunded."
    assert regex_hits("city_name", t) == []


def test_city_still_found_in_real_addresses():
    t = "She lives in Boise ID 83701 and works at 1450 Broadway, Oakland, CA 94612."
    assert {"Boise", "Oakland"} <= set(regex_hits("city_name", t))


def test_swift_needs_an_upper_case_code():
    assert "required" not in regex_hits("swift_bic_code", "BIC code is required.")
    assert "CHASUS33" in regex_hits("swift_bic_code", "SWIFT: CHASUS33")


def test_plain_dates_are_not_dob_but_real_dobs_are():
    assert regex_hits("date_of_birth", "requested by December 4, 2026") == []
    assert "March 3, 1985" in regex_hits("date_of_birth", "Patient DOB: March 3, 1985")
    assert "04/12/2010" in regex_hits("date_of_birth", "born on 04/12/2010")


def test_card_expiry_not_inside_a_full_date():
    assert regex_hits("card_expiration_date", "meeting on 11/12/2026") == []
    assert "12/27" in regex_hits("card_expiration_date", "card 4111 1111 1111 1111, expiry 12/27")


def test_station_is_not_a_street_suffix():
    assert regex_hits("street_address", "Car 3071 were delayed at MacArthur station.") == []
    assert regex_hits("street_address", "1450 Broadway Street")


# ── merger ──────────────────────────────────────────────────────────────────

def merge(t, spans):
    return [(s.text, s.entity_id) for s in SpanMerger().merge_all(spans, CFG.entities_by_id, t)]


def test_full_gliner_name_beats_a_fragment_inside_it():
    t = "Thanks to Hope Rivera and Kevin Brown."
    out = merge(t, [span("Rivera", t, "person_name", conf=0.85), span("Hope Rivera", t, "person_name", "ner"),
                    span("Brown", t, "city_name"), span("Kevin Brown", t, "person_name", "ner")])
    assert ("Hope Rivera", "person_name") in out and ("Kevin Brown", "person_name") in out


def test_pattern_still_wins_when_name_does_not_contain_it_or_is_unsure():
    t = "Email jo@x.com now"
    # partial overlap, not containment -> unchanged rule: pattern wins
    out = merge(t, [span("jo@x.com", t, "email_address"), span("Email jo", t, "person_name", "ner")])
    assert ("jo@x.com", "email_address") in out
    t2 = "Hope Rivera"
    out2 = merge(t2, [span("Rivera", t2, "person_name", conf=0.85),
                      span("Hope Rivera", t2, "person_name", "ner", conf=0.5)])
    # The pattern span still WINS (label and decision unchanged), but it is a fragment of the unsure model span that
    # contains it, so it grows to the full name: leaving "Hope" visible was a partial leak (BM-036 widen step).
    assert out2 == [("Hope Rivera", "person_name")]


def test_gliner_dates_are_not_card_numbers():
    t = "by December 4, 2026 and on 11/12/2026, card 4111111111111111"
    out = merge(t, [span("December 4, 2026", t, "credit_card_number", "ner"),
                    span("11/12/2026", t, "credit_card_number", "ner"),
                    span("4111111111111111", t, "credit_card_number", "ner")])
    assert out == [("4111111111111111", "credit_card_number")]


# ── orchestrator helpers / NER list detection ───────────────────────────────

def test_order_id_number_becomes_booking_reference_but_a_card_stays_a_card():
    t = "Order ID 4111111111111111 and my card 5500000000000004"
    out = _relabel_order_ids(t, [span("4111111111111111", t, "credit_card_number"),
                                 span("5500000000000004", t, "credit_card_number")], CFG)
    assert [s.entity_id for s in out] == ["booking_reference", "credit_card_number"]


def test_multiline_name_span_is_cut_at_the_newline():
    t = "Kevin Brown\n- Hope"
    out = _trim_multiline_spans([span(t, t, "person_name")], frozenset({"person_name"}))
    assert [s.text for s in out] == ["Kevin Brown"]


def test_name_list_detection():
    assert _NAME_LIST_RE.search("agents: Kevin Brown, Grace White, Hope Rivera, Wei Chen.")
    assert _NAME_LIST_RE.search("Agents:\n- Kevin Brown\n- Hope Rivera\n- Wei Chen")
    assert not _NAME_LIST_RE.search("Thank Kevin Brown for the help.")
