"""16 Dec e2e: "My bank account number is ..." masked the words "My bank" as a bank name. Root cause: the suffix word of the first bank_name
pattern (Bank|Trust|Savings|...) was matched case-insensitively, so ANY capitalised word + the common word "bank" qualified. The suffix of a
proper name is written Capitalised or ALL CAPS."""
import pytest

from config import AppConfig
from pipeline.pattern_layer import PatternLayer


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex patterns only
    return PatternLayer(AppConfig())


def found(layer, text):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == "bank_name"]


@pytest.mark.parametrize("text", [
    "My bank account number is 123456789012",
    "My bank called me.", "Our savings are low.", "The trust is irrevocable.", "My financial plan is fine.", "Ask my bank.",
])
def test_a_common_word_before_a_lower_case_bank_word_is_not_a_bank_name(layer, text):
    assert found(layer, text) == []


@pytest.mark.parametrize("text,value", [
    ("Paid to Chase Bank today", "Chase Bank"),
    ("Account at First National Bank.", "First National Bank"),
    ("Account at FIRST NATIONAL BANK.", "FIRST NATIONAL BANK"),
    ("Member of Community Credit Union", "Community Credit Union"),
    ("Pacific Savings holds it", "Pacific Savings"),
    ("Acme Bancorp reported", "Acme Bancorp"),
])
def test_real_bank_names_are_still_found(layer, text, value):
    assert value in found(layer, text)
