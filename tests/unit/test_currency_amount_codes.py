"""financial_amount accepts any ISO 4217 currency code, before or after the number, in the number formats used worldwide,
and rejects a three-letter word that is not a currency or an ambiguous code with no money-like number."""
import pytest

from config import AppConfig
from pipeline.pattern_layer import PatternLayer
from pipeline.span_merger import SpanMerger
from pipeline.validators import VALIDATORS


@pytest.fixture(scope="module")
def parts():
    PatternLayer._build_analyzer = lambda self: None          # regex patterns only: no Presidio / spaCy needed
    cfg = AppConfig()
    return PatternLayer(cfg), cfg.entities_by_id


def amounts(parts, text):
    layer, entities = parts
    spans = layer._run_custom_patterns(text)
    return [s.text for s in SpanMerger().merge_all(spans, entities, text) if s.entity_id == "financial_amount"]


@pytest.mark.parametrize("text,value", [
    ("Invoice total LKR 34,650.00 due Friday", "LKR 34,650.00"),
    ("Fee PHP 61,250.00 per month", "PHP 61,250.00"),
    ("Paid NZD 64.90 at checkout", "NZD 64.90"),
    ("Price VND 18.500.000 incl. tax", "VND 18.500.000"),
    ("Salary IDR 12.450.000 monthly", "IDR 12.450.000"),
    ("Deposit KES 15,000 received", "KES 15,000"),
    ("Cena PLN 2 500,00 brutto", "PLN 2 500,00"),
    ("Balance SEK 1250 today", "SEK 1250"),
    ("Claim ZAR 8,400.50 approved", "ZAR 8,400.50"),
    ("Total 1,200.00 NZD payable", "1,200.00 NZD"),
    ("Amount 2 500,00 PLN net", "2 500,00 PLN"),
    ("Charged 300 DKK yesterday", "300 DKK"),
    ("Old list still works USD 500 now", "USD 500"),
    ("Old list still works 500 EUR now", "500 EUR"),
    ("Dollar sign form $36,490.00 stays", "$36,490.00"),
])
def test_amount_with_any_iso_code_is_found(parts, text, value):
    assert amounts(parts, text) == [value]


@pytest.mark.parametrize("text", [
    "Call the FAX 12345 line",
    "Room ABC 301 is free",
    "See PDF 2024 for details",
    "TOP 10 reasons to visit",
    "ALL 100 students passed",
    "Press SOS 911 in an emergency",
    "We will TRY 3 times",
])
def test_non_currency_or_ambiguous_word_with_plain_number_is_not_an_amount(parts, text):
    assert amounts(parts, text) == []


@pytest.mark.parametrize("text,value", [
    ("Refund ALL 1,250.00 issued", "ALL 1,250.00"),
    ("Cost TRY 450.50 including VAT", "TRY 450.50"),
])
def test_ambiguous_code_with_money_like_number_is_an_amount(parts, text, value):
    assert amounts(parts, text) == [value]


@pytest.mark.parametrize("value,ok", [
    ("$36,490.00", True), ("USD 500", True), ("5K USD", True), ("QQQ 500", False),
    ("TOP 10", False), ("TOP 10.50", True), ("34,650.00 LKR", True),
])
def test_validator_directly(value, ok):
    assert VALIDATORS["currency_amount"](value) is ok
