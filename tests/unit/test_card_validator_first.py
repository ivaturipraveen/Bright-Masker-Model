"""When the card patterns accept any digit groups, so pieces of IBANs and track data were masked as credit cards
(NVIDIA 141 test half: 64 false card masks, 34 from regex). A card candidate must pass Luhn unless a card word is nearby."""
import pytest

from config import AppConfig, Config
from pathlib import Path
from pipeline.pattern_layer import PatternLayer
from pipeline.span_merger import SpanMerger

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None
    return PatternLayer(AppConfig(settings=Config(model_profile="nvidia")))        # one entities file; the 141-entity (nvidia) profile


def cards(layer, text):
    spans = layer._run_custom_patterns(text)
    return [s.text for s in SpanMerger().merge_all(spans, layer._config.entities_by_id, text) if s.entity_id == "credit_card_number"]


@pytest.mark.parametrize("text", [
    "Please transfer to PT78 6515 6632 3154 1880 2726 9 today",          # real false masks from the test half
    "Reimbursement goes to IT33 F529 8591 3797 7436 7600 716",
    "He provided his IBAN as AU12 3456 7890 1234 5678 90",
])
def test_pieces_of_an_iban_are_not_a_card(layer, text):
    assert cards(layer, text) == []


@pytest.mark.parametrize("text,value", [
    ("Pay 4111 1111 1111 1111 now", "4111 1111 1111 1111"),            # Visa test number, valid Luhn
    ("Pay 5555-5555-5555-4444 now", "5555-5555-5555-4444"),            # Mastercard test number
    ("Amex 3782 822463 10005 on file", "3782 822463 10005"),           # Amex 4-6-5
])
def test_a_valid_bare_card_is_still_found(layer, text, value):
    assert value in cards(layer, text)


def test_a_card_word_nearby_keeps_a_number_that_fails_luhn(layer):
    assert cards(layer, "Credit card number 1234 5678 9012 3456") != []    # typed with a card word: masked even if mistyped (leak safety)


def test_a_bare_number_that_fails_luhn_is_not_a_card(layer):
    assert cards(layer, "Ref 1234 5678 9012 3456 closed") == []
