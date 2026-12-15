"""B6 (BM-151 RC6): a role is not a person ("the applicant"), unless a real name is attached. Only MODEL (gliner) spans are
dropped; the role list is data (`person_name.deny_role_words` / `role_determiners` in the yaml). Texts are v5 rows."""
import pytest
from pydantic import ValidationError

from config import AppConfig, EntityConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
E = CFG.entities_by_id


def span(value, text, detector="gliner", entity="person_name"):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity, display_name=entity, confidence=0.99,
                        source="ner" if detector == "gliner" else "pattern", match_length=len(value), detector=detector)


def merged(spans, text):
    return [s.text for s in SpanMerger().merge_all(spans, E, text)]


@pytest.mark.parametrize("value,text", [
    ("The applicant", "The applicant then continued to be held in the Foreigners' Department of"),                    # v5-public-tab-001-101231-1810
    ("the applicant", "In October 1983, the applicant broke into a family home, where he stabbed"),                    # v5-public-tab-001-170347-1658
    ("the applicant", "In his written observations, the applicant informed the Court of Appeal that"),                 # v5-public-tab-001-57871-5542
    ("applicant", "complained that applicant was not heard"),
    ("the patients", "the patients were told to wait in the ward"),
])
def test_role_phrase_alone_is_not_a_person(value, text):
    assert merged([span(value, text)], text) == []


def test_role_followed_by_name_masks_the_name():
    text = "The applicant, Mr Ivan Petrov, complained that the applicant was not heard."
    out = merged([span("The applicant", text), span("Ivan Petrov", text), span("the applicant", text[text.index("that"):])], text)
    assert "Ivan Petrov" in out and "The applicant" not in out


def test_role_word_inside_a_real_name_span_is_kept():
    text = "The applicant Ivan Petrov was born in 1970."
    assert merged([span("The applicant Ivan Petrov", text)], text) == ["The applicant Ivan Petrov"]


def test_presidio_span_is_not_dropped_by_the_role_rule():
    text = "The applicant then continued"
    assert merged([span("The applicant", text, detector="presidio")], text) == ["The applicant"]   # model spans only


def test_role_words_come_from_the_yaml():
    cfg = E["person_name"]
    assert "applicant" in cfg.deny_role_words and "the" in cfg.role_determiners


def test_role_determiners_without_words_is_rejected():
    with pytest.raises(ValidationError):
        EntityConfig(id="x", display_name="x", masking={"strategy": "redact", "format": "[X {n}]"}, role_determiners=["the"])
