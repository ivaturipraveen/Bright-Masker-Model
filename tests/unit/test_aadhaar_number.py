"""an Indian Aadhaar number written after the word Aadhaar was left readable by the rule layer (the model found it only by luck, as a
state id at 0.60). Rule: the word Aadhaar/Aadhar/UIDAI (or "UID Aadhaar") followed by exactly 12 digits, grouped 4-4-4 or not, is a national id.
Keyword-anchored, so no checksum is needed and a bare 12-digit run is NOT claimed (that stays a model / policy question). 141 profile."""
import pytest

from config import AppConfig, Config
from pathlib import Path
from pipeline.pattern_layer import PatternLayer

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex only
    return PatternLayer(AppConfig(settings=Config(model_profile="nvidia")))        # one entities file; the 141-entity (nvidia) profile


def found(layer, text):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == "national_id"]


@pytest.mark.parametrize("text,value", [
    ("My Aadhaar number is 1234 5678 9012", "1234 5678 9012"),             # an end-to-end sentence
    ("Aadhaar: 234567890123", "234567890123"),
    ("Aadhar no. 2345-6789-0124 on file", "2345-6789-0124"),
    ("Please verify Aadhaar card number 2345 6789 0124.", "2345 6789 0124"),
    ("UIDAI 2345 6789 0124", "2345 6789 0124"),
])
def test_a_number_after_the_aadhaar_word_is_found(layer, text, value):
    assert value in found(layer, text)


@pytest.mark.parametrize("text", [
    "Aadhaar is accepted at the bank.",
    "My Aadhaar number is 12345.",                                         # too short
    "Aadhaar 1234 5678 90123",                                             # 13 digits
    "Call 2345 6789 0124 tomorrow.",                                       # no Aadhaar word: not claimed
])
def test_other_text_is_not_claimed(layer, text):
    assert found(layer, text) == []
