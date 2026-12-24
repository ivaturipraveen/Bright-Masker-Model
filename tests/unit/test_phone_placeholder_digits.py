"""bare digit runs like 1234567890 or 0000000000 are placeholders, not phone numbers.
No value list: the rule is a shape (one repeated digit, or an unbroken counting run up or down). A phone word nearby still keeps the number."""
import pytest

from pipeline.validators import phone_shape


@pytest.mark.parametrize("v", ["1234567890", "0123456789", "9876543210", "0000000000", "5555555555", "123-456-7890", "(111) 111-1111"])
def test_counting_and_repeated_digit_runs_are_not_phone_shaped(v):
    assert phone_shape(v) is False


@pytest.mark.parametrize("v", ["415-555-0100", "(212) 555-0147", "+44 20 7946 0958", "8005551212", "555-0100", "415-555-0100 x123"])
def test_real_looking_numbers_stay_phone_shaped(v):
    assert phone_shape(v) is True


def _merged(text):
    from config import AppConfig
    from pipeline.pattern_layer import PatternLayer
    from pipeline.span_merger import SpanMerger
    PatternLayer._build_analyzer = lambda self: None
    layer = PatternLayer(AppConfig())
    return [s.text for s in SpanMerger().merge_all(layer._run_custom_patterns(text), layer._config.entities_by_id, text) if s.entity_id == "phone_number"]


def test_through_the_merger_a_bare_counting_run_is_dropped_but_a_phone_word_keeps_it():
    assert _merged("Number 1234567890") == []
    assert _merged("Phone: 1234567890") == ["1234567890"]
    assert _merged("Reach me on 415-555-0100") == ["415-555-0100"]
