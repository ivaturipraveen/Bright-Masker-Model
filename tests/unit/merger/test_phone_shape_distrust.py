"""16 Dec e2e: typed gibberish "=ihkjbnmuhy8upo;lk" was masked as a phone number by the NER model alone (confidence 1.0, one digit in 14 characters).
A phone_number proposed ONLY by GLiNER is believed only when the value is numeric enough to be a phone number (`distrust_unless: phone_chars`: at least 6 digits and not
more letters than digits). Not the stricter phone_shape: a model-found 13-digit number must stay masked (test_fit_check, fail-safe)."""
import pytest
from pydantic import ValidationError

from config import AppConfig, EntityConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

E = AppConfig().entities_by_id
M = SpanMerger()


def sp(text, value, detector):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id="phone_number", display_name="phone_number", confidence=1.0,
                        source="pattern" if detector == "regex" else "ner", match_length=len(value), detector=detector)


def kept(text, *spans):
    return [s.text for s in M.merge_all(list(spans), E, text)]


def test_yaml_declares_the_distrust():
    assert E["phone_number"].distrust_alone == ["gliner"] and E["phone_number"].distrust_unless == "phone_chars"


@pytest.mark.parametrize("value", ["ihkjbnmuhy8upo", "lk", "abc12", "55501"])
def test_lone_model_phone_without_the_shape_of_a_phone_is_dropped(value):
    t = f"={value};x"
    assert kept(t, sp(t, value, "gliner")) == []


@pytest.mark.parametrize("value", ["415-555-0192", "(419) 555-8923", "+44 20 7946 0958", "555-1234", "1787765862384"])
def test_lone_model_phone_with_a_phone_shape_is_kept(value):
    t = f"Call {value} today"
    assert kept(t, sp(t, value, "gliner")) == [value]


def test_the_rule_only_concerns_the_model_a_regex_phone_is_untouched():
    t = "Call 415-555-0192 today"
    assert kept(t, sp(t, "415-555-0192", "regex")) == ["415-555-0192"]


def test_unknown_validator_name_fails_at_load():
    with pytest.raises(ValidationError):
        EntityConfig(id="x", display_name="x", description="x", distrust_alone=["gliner"], distrust_unless="no_such_validator")
