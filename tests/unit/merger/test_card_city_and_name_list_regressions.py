"""Findings of the team-mate review of commit 3305278 that were still real on 0db6a3f
(BM-090, BM-092..095). Real cases from that review; no model needed."""
import re
import time

import pytest

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.ner_layer import _NAME_LIST_RE, _NAME_ITEM_RE
from pipeline.orchestrator import _relabel_order_ids

CFG = AppConfig()


def span(text, full, entity_id, start=None):
    start = full.index(text) if start is None else start
    return DetectedSpan(text=text, start=start, end=start + len(text), entity_id=entity_id,
                        display_name=entity_id, confidence=1.0, source="pattern",
                        match_length=len(text))


def hits(entity_id, text):
    return [m.group(1) if m.lastindex else m.group()
            for p in CFG.entities_by_id[entity_id].patterns
            for m in re.finditer(p.regex, text, re.IGNORECASE | re.MULTILINE)]


# ── BM-090: a card must not leak because the relabel runs before the selection filter ──
T = "Order ID: 4111 1111 1111 1111 has shipped."


def _card():
    return [span("4111 1111 1111 1111", T, "credit_card_number")]


def test_card_stays_a_card_when_only_cards_are_selected():
    out = _relabel_order_ids(T, _card(), CFG, {"credit_card_number"})
    assert [s.entity_id for s in out] == ["credit_card_number"]


def test_card_stays_a_card_when_the_selection_has_no_booking_reference():
    out = _relabel_order_ids(T, _card(), CFG, {"credit_card_number", "email_address"})
    assert [s.entity_id for s in out] == ["credit_card_number"]


def test_order_id_still_relabelled_with_no_selection_or_when_selected():
    assert _relabel_order_ids(T, _card(), CFG, None)[0].entity_id == "booking_reference"
    assert _relabel_order_ids(T, _card(), CFG, {"booking_reference"})[0].entity_id == "booking_reference"


# ── BM-092: state codes that are ordinary words ──
@pytest.mark.parametrize("t", ["Patient ID: 48213", "Employee ID: 4471", "Order ID: 77812",
                               "Status OK.", "Either A or B", "Is it IN: yes"])
def test_common_words_are_not_cities(t):
    assert hits("city_name", t) == []


@pytest.mark.parametrize("t,city", [
    ("She lives in Boise, ID", "Boise"),
    ("Mail to Boise ID 83701", "Boise"),
    ("Office: 1450 Broadway, Oakland, CA 94612", "Oakland"),
    ("Springfield OR 97477", "Springfield"),
    ("Austin TX 78701", "Austin"),
])
def test_real_cities_are_still_found(t, city):
    assert city in hits("city_name", t)


# ── BM-093: name lists ──
@pytest.mark.parametrize("t", [
    "Kevin Brown, Hope Rivera and Wei Chen met today.",
    "Kevin Brown, Hope Rivera, and Wei Chen met today.",
    "Kevin Brown and Hope Rivera and Wei Chen met today.",
    "Attendees:\n- Anne-Marie Dubois\n- Kevin Brown\n- Hope Rivera",
    "Attendees: Sean O'Brien, Ronald McDonald, José García",
])
def test_name_lists_are_detected(t):
    assert _NAME_LIST_RE.search(t)


@pytest.mark.parametrize("t,items", [
    ("Anne-Marie Dubois, Kevin Brown, Hope Rivera", ["Anne-Marie Dubois", "Kevin Brown", "Hope Rivera"]),
    ("Sean O'Brien, Ronald McDonald, José García", ["Sean O'Brien", "Ronald McDonald", "José García"]),
])
def test_each_list_item_is_found(t, items):
    assert [m.group() for m in _NAME_ITEM_RE.finditer(t)] == items


@pytest.mark.parametrize("t", ["Thank Kevin Brown for the help.", "Kevin Brown and Hope Rivera met.",
                               "I like Paris and London and Rome."])
def test_ordinary_text_is_not_a_name_list(t):
    assert not _NAME_LIST_RE.search(t)


def test_name_list_regex_is_not_quadratic():
    for bad in ("Kevin Brown, " * 3000, "Kevin Brown and " * 3000, "Kevin " * 20000,
                "Anne-Marie-" * 8000, "A" + "a" * 50000):
        t0 = time.perf_counter()
        _NAME_LIST_RE.search(bad)
        assert time.perf_counter() - t0 < 3.0


# ── BM-094: SWIFT needs a keyword, not just 8 capital letters ──
@pytest.mark.parametrize("t", ["HOSPITAL DISCHARGE SUMMARY MEDICINE LIST ATTACHED",
                               "RESET your password. REFUNDED. APPROVED. STATEMENT"])
def test_capital_words_are_not_swift_codes(t):
    assert hits("swift_bic_code", t) == []


@pytest.mark.parametrize("t,code", [("SWIFT: CHASUS33", "CHASUS33"),
                                    ("The SWIFT code is DEUTDEFFXXX", "DEUTDEFFXXX"),
                                    ("BIC DEUTDEFF", "DEUTDEFF"),
                                    ("DEUTDEFF is the swift code", "DEUTDEFF"),
                                    ("Wire Code: HSBCGB2L", "HSBCGB2L")])
def test_keyword_swift_codes_are_still_found(t, code):
    assert code in hits("swift_bic_code", t)


# ── BM-095: card expiry needs a card/expiry word, not just MM/YYYY ──
@pytest.mark.parametrize("t", ["Report for 12/2027. Due 01/2027.", "Meeting 03/2026", "Version 11-27 released"])
def test_plain_month_year_is_not_a_card_expiry(t):
    assert hits("card_expiration_date", t) == []


@pytest.mark.parametrize("t,v", [("Expiry: 12/2027", "12/2027"),
                                 ("expires 12/27", "12/27"),
                                 ("Card 4111 1111 1111 1111 12/26 CVV 123", "12/26"),
                                 ("Visa ending 4242 exp 09/2028", "09/2028"),
                                 ("valid thru 05-28", "05-28")])
def test_card_expiry_with_a_card_word_is_still_found(t, v):
    assert v in hits("card_expiration_date", t)


# ── BM-093 part 2: an unusual name in a list that Presidio misses must not leak ──
def _layer_that_says_person():
    from pipeline.ner_layer import NerLayer
    layer = NerLayer(CFG)
    layer._model = object()                       # the rescan only checks it is loaded
    layer._run_group = lambda chunk, labels: [{"text": chunk, "score": 0.99}]
    return layer


def _persons(layer, text, confirmed):
    pat = [span(n, text, "person_name") for n in confirmed]
    return {s.text for s in layer._rescan_name_lists(text, [], pat) if s.entity_id == "person_name"}


def test_list_item_missed_by_presidio_is_kept_when_two_others_are_confirmed():
    t = "Attendees:\n- Anne-Marie Dubois\n- Kevin Brown\n- Hope Rivera"
    assert _persons(_layer_that_says_person(), t, ["Kevin Brown", "Hope Rivera"]) == {
        "Anne-Marie Dubois", "Kevin Brown", "Hope Rivera"}


def test_list_with_fewer_than_two_confirmed_names_keeps_only_the_confirmed():
    t = "Streets: Powell Street, Market Street, Mission Street"
    assert _persons(_layer_that_says_person(), t, ["Powell Street"]) == {"Powell Street"}
    assert _persons(_layer_that_says_person(), t, []) == set()
