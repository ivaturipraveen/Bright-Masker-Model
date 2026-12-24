""""My bank account number is 123456789012" gave the 12 digits the label phone_number (regex) or drivers_license (model). The bank-account
patterns needed "number:" or digit groups; the everyday form "bank account number is <digits>" had none. Keyword-anchored, so the label is decided by
the words, not by the shape of the digits. A bare run of digits with no bank words is NOT claimed."""
import pytest

from config import AppConfig, Config
from pathlib import Path
from pipeline.pattern_layer import PatternLayer
from pipeline.span_merger import SpanMerger

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex only
    return PatternLayer(AppConfig(settings=Config(model_profile="nvidia")))        # one entities file; the 141-entity (nvidia) profile


def label_of(layer, text, value):
    spans = layer._run_custom_patterns(text)
    merged = SpanMerger().merge_all(spans, layer._config.entities_by_id, text)
    return [s.entity_id for s in merged if s.text == value]


@pytest.mark.parametrize("text,value", [
    ("My bank account number is 123456789012", "123456789012"),            # an end-to-end sentence
    ("my bank account number is 98765432101", "98765432101"),
    ("The bank account is 123456789012.", "123456789012"),
    ("Bank account number is 4455667788", "4455667788"),
    ("Please use bank account no. 123456789012 for the refund", "123456789012"),
])
def test_the_spoken_form_gets_the_bank_account_label(layer, text, value):
    assert label_of(layer, text, value) == ["bank_account_number"]


@pytest.mark.parametrize("text,value", [
    ("Call 123456789012 tomorrow", "123456789012"),
    ("My bank is closed 123456789012", "123456789012"),
])
def test_digits_without_bank_account_words_are_not_called_a_bank_account(layer, text, value):
    assert "bank_account_number" not in label_of(layer, text, value)


@pytest.mark.parametrize("text,value", [
    ("The vendor note lists acct # 781004552190. Is that the account on file?", "781004552190"),   # a client case: model said student_id
    ("Acct no. 55667788", "55667788"),
    ("acc number: 123456789012", "123456789012"),
    ("Please wire to A/C 4455667788 today", "4455667788"),
])
def test_the_acct_abbreviation_gets_the_bank_account_label(layer, text, value):
    """'acct #' was not a bank keyword, so the digits went to the model, which called them student_id at 0.9999; AskBART selects only the
    bank-account ids, so the value was silently left visible."""
    assert label_of(layer, text, value) == ["bank_account_number"]


@pytest.mark.parametrize("text,value", [("The acct manager called 123456789012", "123456789012"), ("act # 123456789012", "123456789012")])
def test_acct_without_the_number_marker_is_not_claimed(layer, text, value):
    assert "bank_account_number" not in label_of(layer, text, value)
