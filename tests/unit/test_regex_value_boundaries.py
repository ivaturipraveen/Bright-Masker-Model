"""Regression: two regex rules took a value that is not one.
the 5-digit zipcode rule fired on the digits inside the employee id "EMP10245" (its look-behind only refused a digit, not a letter).
the street_address rule starts the value right after the keyword, so "Billing Address is 24 MG Road" captured "is 24 MG Road" (the verb is not the address)."""
import pytest

from config import AppConfig
from pipeline.pattern_layer import PatternLayer


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex patterns only
    return PatternLayer(AppConfig())


def found(layer, text, eid):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == eid]


@pytest.mark.parametrize("text", ["Employee ID EMP10245 joined.", "Ref AB12345 was closed", "order#12345X shipped", "code x94105y"])
def test_digits_inside_a_longer_alphanumeric_token_are_not_a_zipcode(layer, text):
    assert found(layer, text, "zipcode") == []


@pytest.mark.parametrize("text,value", [("Ship to Austin, TX 78701 today", "78701"), ("ZIP: 94105.", "94105"), ("(10001)", "10001"), ("zip 02139, MA", "02139")])
def test_a_standalone_zip_is_still_found(layer, text, value):
    assert value in found(layer, text, "zipcode")


@pytest.mark.parametrize("text,value", [
    ("Billing Address is 24 MG Road, Bengaluru", "24 MG Road"),
    ("Home Address: 12 Baker Street", "12 Baker Street"),
    ("Delivery Address 5 Park Avenue", "5 Park Avenue"),
    ("My billing address is 4821 Maple Avenue", "4821 Maple Avenue"),
])
def test_the_verb_after_the_keyword_is_not_part_of_the_address(layer, text, value):
    got = found(layer, text, "street_address")
    assert got and all(not g.lower().startswith(("is ", "are ")) for g in got), got
    assert any(g.startswith(value.split()[0]) for g in got), got
