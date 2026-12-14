"""BM-078 / BM-045: a keyword-anchored pattern must capture only the value, and a keyword must not turn the next word into an id."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
from config import AppConfig  # noqa: E402
from pipeline.pattern_layer import PatternLayer  # noqa: E402


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex patterns only: no Presidio / spaCy needed
    return PatternLayer(AppConfig())


def found(layer, entity_id, text):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == entity_id]


@pytest.mark.parametrize("text,value", [
    ("NPI: 2060950625", "2060950625"),
    ("The provider NPI 2060950625 is active.", "2060950625"),
    ("NPI#2060950625", "2060950625"),
    ("NPI-2060950625", "2060950625"),
    ("National Provider Identifier: 2060950625", "2060950625"),
])
def test_npi_span_is_the_ten_digits_only(layer, text, value):
    assert found(layer, "npi_number", text) == [value]


@pytest.mark.parametrize("text", [
    "The policyholder signed the form.",
    "POLICYHOLDER: Maria Lopez",
    "Policy holder John called yesterday.",
    "Policy details are on page two.",
])
def test_policy_keyword_alone_does_not_make_the_next_word_an_id(layer, text):
    assert found(layer, "insurance_policy_number", text) == []


@pytest.mark.parametrize("text,value", [
    ("POLICY #AB12345678", "AB12345678"),
    ("Policy: 99887766", "99887766"),
    ("INSURANCE POLICY ID: HL-445-2210", "HL-445-2210"),
    ("Policy Number: ZX90-4417", "ZX90-4417"),
])
def test_real_policy_numbers_are_still_found(layer, text, value):
    assert value in found(layer, "insurance_policy_number", text)
