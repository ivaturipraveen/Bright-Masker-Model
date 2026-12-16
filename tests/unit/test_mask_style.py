"""Mask token style is one setting (MASK_TOKEN_STYLE), not 105 hardcoded strings (CTO request 16 Dec)."""
import pytest

from config import AppConfig, Config
from exceptions import ConfigValidationError
from models.schemas import DetectedSpan
from pipeline.masking_engine import MaskingEngine
from strategies.masking_strategies import restyle


def _span(entity_id, text, start):
    return DetectedSpan(text=text, start=start, end=start + len(text), entity_id=entity_id,
                        display_name=entity_id, confidence=1.0, source="pattern")


def _mask(text, spans, **settings):
    masked, _ = MaskingEngine(AppConfig(settings=Config(**settings))).mask(text, spans)
    return masked


def test_default_style_is_curly_label_colon_number():
    out = _mask("Joy Peterson and Sam Lee", [_span("person_name", "Joy Peterson", 0), _span("person_name", "Sam Lee", 17)])
    assert out == "{PERSON:1} and {PERSON:2}"


def test_label_with_spaces_gets_underscores():
    assert _mask("card 4242", [_span("card_last4", "4242", 5)]) == "card {CARD_LAST4:1}"


def test_style_is_a_setting_not_code():
    out = _mask("Joy Peterson", [_span("person_name", "Joy Peterson", 0)], mask_token_style="<<{label}-{n}>>")
    assert out == "<<PERSON-1>>"


def test_empty_style_keeps_the_entity_format_unchanged():
    assert _mask("Joy Peterson", [_span("person_name", "Joy Peterson", 0)], mask_token_style="") == "[PERSON 1]"


def test_non_canonical_formats_are_never_restyled():
    assert restyle("****{last4}", "{{{label}:{n}}}") == "****{last4}"
    assert restyle("[PERSON {n}]", "") == "[PERSON {n}]"


@pytest.mark.parametrize("bad", ["no markers", "{label} only", "{n} only", "{label}{n}{oops}"])
def test_bad_style_fails_at_startup(bad):
    with pytest.raises(ConfigValidationError):
        AppConfig(settings=Config(mask_token_style=bad))
