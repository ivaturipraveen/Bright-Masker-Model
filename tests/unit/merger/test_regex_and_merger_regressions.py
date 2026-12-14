"""Review round 2 (of commit 0db6a3f): cases that are correct on the working tree must stay correct. Regex layer + merger only, no model."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
from config import AppConfig  # noqa: E402
from pipeline.pattern_layer import PatternLayer  # noqa: E402
from pipeline.span_merger import SpanMerger  # noqa: E402

CFG = AppConfig()


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None
    return PatternLayer(CFG)


def merged(layer, text):
    return SpanMerger().merge_all(layer._run_custom_patterns(text), CFG.entities_by_id, text)


def test_court_case_number_is_masked_whole_and_nothing_else_is(layer):
    t = "Case No. 2024-CV-01873 filed in court by the plaintiff."
    got = [(s.entity_id, s.text) for s in merged(layer, t)]
    assert ("case_number", "2024-CV-01873") in got
    assert not any(e == "street_address" for e, _ in got)         # "01873 filed in court" is not an address
    assert not any("filed in court" in txt for _, txt in got)


@pytest.mark.parametrize("t", ["Patient ID: 48213", "Employee ID: 4471", "Order ID: 77812", "Status OK."])
def test_the_word_id_or_ok_is_not_a_state(layer, t):
    assert not any(s.entity_id in ("us_state", "city_name") for s in merged(layer, t))
