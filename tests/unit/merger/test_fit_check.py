"""Fit check (BM-081): a regex value that fails its entity's validator, has no keyword anchor and no context word
is a look-alike (a 13-digit timestamp is not a phone number) and is dropped. Opt-in per entity in the yaml
(`evidence.fit_validator`); model spans and anchored/context-backed values are never touched."""
import os
import sys

import pytest
from pydantic import ValidationError

from config import AppConfig, EvidencePolicy
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
E = CFG.entities_by_id
M = SpanMerger()


def sp(value, text, entity="phone_number", source="pattern", detector="regex", match_length=None):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity, display_name=entity, confidence=1.0,
                        source=source, match_length=match_length or len(value), detector=detector)


def kept(spans, text):
    return [(s.text, s.entity_id) for s in M.merge_all(spans, E, text)]


def test_yaml_opts_phone_in_with_a_shape_check():
    assert E["phone_number"].evidence.fit_validator == "phone_shape"


def test_timestamp_read_as_phone_is_dropped():
    t = "Build 7 was tagged at 1787765862384 by the bot."
    assert kept([sp("1787765862384", t)], t) == []


def test_valid_phone_is_kept():
    t = "Reach the office on 650-253-0000 today."
    assert kept([sp("650-253-0000", t)], t) == [("650-253-0000", "phone_number")]


def test_implausible_phone_with_a_context_word_is_kept():
    t = "Please call 1787765862384 tomorrow."
    assert kept([sp("1787765862384", t)], t) == [("1787765862384", "phone_number")]


@pytest.mark.parametrize("value", ["(457) 649-2489", "+44 20 7946 0958", "020 7946 0958", "02079460958", "+1 790 434 9855"])
def test_real_looking_numbers_are_kept_even_with_an_invalid_area_code(value):
    """Only the SHAPE is judged (a fake area code or a non-US number must never leak)."""
    t = f"Values {value} listed."
    assert kept([sp(value, t)], t) == [(value, "phone_number")]


@pytest.mark.parametrize("value", ["1787765862384", "17515968510920", "123456"])
def test_digit_runs_with_an_implausible_length_are_dropped(value):
    t = f"Values {value} listed."
    assert kept([sp(value, t)], t) == []


def test_keyword_anchored_regex_match_is_kept_even_if_validator_fails():
    t = "Phone: 12345 ok"
    assert kept([sp("12345", t, match_length=len("Phone: 12345"))], t) == [("12345", "phone_number")]


def test_model_span_is_never_dropped_by_the_fit_check():
    t = "Build 7 was tagged at 1787765862384 by the bot."
    assert kept([sp("1787765862384", t, source="ner", detector="gliner")], t) == [("1787765862384", "phone_number")]


def test_entity_without_the_flag_is_untouched():
    assert E["zipcode"].evidence is None or E["zipcode"].evidence.fit_validator is None
    assert kept([sp("264810", "zip 264810 here", "zipcode")], "zip 264810 here") == [("264810", "zipcode")]


def test_no_text_means_no_fit_check():
    assert [s.text for s in M.merge_all([sp("1787765862384", "x 1787765862384 y")], E, "")] == ["1787765862384"]


def test_fit_validator_must_be_a_known_validator():
    with pytest.raises(ValidationError):
        EvidencePolicy(authority="pattern", fit_validator="nope")


def test_competing_label_survives_when_the_phone_candidate_is_dropped():
    t = "Build 7 was tagged at 1787765862384 by the bot."
    other = sp("1787765862384", t, entity="transaction_id")
    assert kept([sp("1787765862384", t), other], t) == [("1787765862384", "transaction_id")]


def test_idempotent_and_order_independent():
    t = "Values 650-253-0000 and 1787765862384 are listed."
    a, b = sp("650-253-0000", t), sp("1787765862384", t)
    assert kept([a, b], t) == kept([b, a], t) == [("650-253-0000", "phone_number")]


# ---- ssn: a bare 9-digit run with no SSN word near it is an order/account/routing number, not an SSN ------------
def test_yaml_opts_ssn_in_with_a_shape_check():
    assert E["ssn"].evidence.fit_validator == "ssn_shape"


def test_bare_nine_digits_without_ssn_context_lose_the_ssn_label():
    t = "Order reference 732329566 shipped this morning."
    assert kept([sp("732329566", t, entity="ssn")], t) == []


def test_bare_nine_digits_with_ssn_context_are_kept():
    t = "Applicant SSN 732329566 on file."
    assert kept([sp("732329566", t, entity="ssn")], t) == [("732329566", "ssn")]


@pytest.mark.parametrize("value", ["732-32-9566", "732 32 9566"])
def test_formatted_ssn_is_kept_without_context(value):
    t = f"Reference {value} noted."
    assert kept([sp(value, t, entity="ssn")], t) == [(value, "ssn")]


def test_routing_number_label_wins_when_the_bare_ssn_candidate_is_dropped():
    t = "Wire 021000021 today."
    out = kept([sp("021000021", t, entity="ssn"), sp("021000021", t, entity="bank_routing_number")], t)
    assert out == [("021000021", "bank_routing_number")]


@pytest.mark.parametrize("value,ok", [("732329566", False), ("73232956", True), ("7323295661", True),
                                      ("732-32-9566", True), ("a732329566", True)])
def test_ssn_shape_only_rejects_exactly_nine_bare_digits(value, ok):
    from pipeline.validators import VALIDATORS
    assert VALIDATORS["ssn_shape"](value) is ok


# ---- routing (ABA checksum) and VIN (ISO 3779 check digit): an invalid value with no keyword is a look-alike -------------
@pytest.mark.parametrize("value,ok", [("021000021", True), ("011401533", True), ("091000019", True), ("021000022", False),
                                      ("12345678", False), ("1234567890", False), ("02100002a", False)])
def test_aba_checksum(value, ok):
    from pipeline.validators import VALIDATORS
    assert VALIDATORS["aba"](value) is ok


@pytest.mark.parametrize("value,ok", [("1HGCM82633A004352", True), ("1hgcm82633a004352", True), ("WBA8E9C50GK645123", False),
                                      ("1HGCM82634A004352", False), ("1HGCM82633A00435", False), ("1HGCM82633A0043521", False),
                                      ("1HGCM82633I004352", False)])
def test_vin_check_digit(value, ok):
    from pipeline.validators import VALIDATORS
    assert VALIDATORS["vin"](value) is ok


def test_yaml_opts_routing_and_vin_in():
    assert E["bank_routing_number"].evidence.fit_validator == "aba" and E["bank_routing_number"].evidence.context
    assert E["vehicle_vin"].evidence.fit_validator == "vin" and E["vehicle_vin"].evidence.context


@pytest.mark.parametrize("entity,bad,good,ctx_text", [
    ("bank_routing_number", "123456789", "021000021", "wire {} today"),
    ("vehicle_vin", "1HGCM82634A004352", "1HGCM82633A004352", "the vehicle {} noted"),
])
def test_invalid_value_without_keyword_is_dropped_valid_or_keyworded_is_kept(entity, bad, good, ctx_text):
    t = f"Reference {bad} done."
    assert kept([sp(bad, t, entity)], t) == []
    t = f"Reference {good} done."
    assert kept([sp(good, t, entity)], t) == [(good, entity)]
    t = ctx_text.format(bad)
    assert kept([sp(bad, t, entity)], t) == [(bad, entity)]
    t = f"Reference {bad} done."
    assert kept([sp(bad, t, entity, match_length=len(bad) + 9)], t) == [(bad, entity)]     # keyword-anchored regex
    assert kept([sp(bad, t, entity, source="ner", detector="gliner")], t) == [(bad, entity)]   # model spans never dropped
