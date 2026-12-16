"""16 Dec e2e (BM-205): with AskBART's ids the unselected date/state/country labels are removed before the merge and the model's wrong runner-up wins:
"15 December 2026" -> card_expiration_date, "Karnataka" -> state_id_number, "India" -> passport_number (all confidence 1.0, no check on what the text looks like).
Fix = the existing evidence machinery, in yaml: a kind proposed ONLY by GLiNER (`distrust_alone`) is believed when the value passes its shape check
(`distrust_unless`) or a keyword that names the kind stands near a value with a digit (`vote_context` makes support 2). Regex spans are never touched."""
import pytest

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger
from pipeline.validators import VALIDATORS

E = AppConfig().entities_by_id
M = SpanMerger()


def sp(text, value, entity_id, detector):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity_id, display_name=entity_id, confidence=1.0,
                        source="pattern" if detector == "regex" else "ner", match_length=len(value), detector=detector)


def kept(text, *spans):
    return [s.text for s in M.merge_all(list(spans), E, text)]


def test_yaml_declares_the_checks():
    for i, v in (("card_expiration_date", "card_expiry_shape"), ("passport_number", "has_digit"), ("state_id_number", "has_digit")):
        assert E[i].distrust_alone == ["gliner"] and E[i].distrust_unless == v, i
    assert E["card_expiration_date"].vote_context, "an expiry keyword must be able to vouch for a model-found date"


@pytest.mark.parametrize("value,ok", [("09/27", True), ("9/2027", True), ("11-28", True), ("12/2029", True), ("03.26", True),
                                      ("15 December 2026", False), ("31 March 2027", False), ("2026-12-20", False), ("14/03/1988", False),
                                      ("13/27", False), ("Q3 2027", False), ("March 2026", False), ("", False)])
def test_card_expiry_shape(value, ok):
    assert VALIDATORS["card_expiry_shape"](value) is ok


@pytest.mark.parametrize("value,ok", [("K1234567", True), ("D6101234", True), ("India", False), ("Karnataka", False), ("", False)])
def test_has_digit(value, ok):
    assert VALIDATORS["has_digit"](value) is ok


@pytest.mark.parametrize("value", ["15 December 2026", "31 March 2027", "2026-12-20", "14/03/1988", "Q3 2027", "March 2026"])
def test_a_date_the_model_alone_calls_a_card_expiry_is_dropped(value):
    t = f"The meeting was held on {value} at noon."
    assert kept(t, sp(t, value, "card_expiration_date", "gliner")) == []


@pytest.mark.parametrize("value", ["09/27", "11/2028", "03/26"])
def test_a_card_expiry_shape_is_believed_without_a_keyword(value):
    t = f"Please note {value} for the record."
    assert kept(t, sp(t, value, "card_expiration_date", "gliner")) == [value]


def test_an_expiry_keyword_vouches_for_a_model_found_date_with_digits():
    t = "The card is valid thru 03 2027 and was renewed."
    assert kept(t, sp(t, "03 2027", "card_expiration_date", "gliner")) == ["03 2027"]


def test_the_keyword_alone_does_not_save_a_value_with_no_digit():
    t = "The card expires next summer."
    assert kept(t, sp(t, "next summer", "card_expiration_date", "gliner")) == []


@pytest.mark.parametrize("eid,value", [("passport_number", "India"), ("state_id_number", "Karnataka")])
def test_a_place_name_the_model_alone_calls_an_id_is_dropped(eid, value):
    t = f"24 MG Road, Bengaluru, {value}"
    assert kept(t, sp(t, value, eid, "gliner")) == []


@pytest.mark.parametrize("eid,value", [("passport_number", "K1234567"), ("state_id_number", "D6101234")])
def test_a_model_found_id_with_digits_is_kept(eid, value):
    t = f"The number {value} is on the form."
    assert kept(t, sp(t, value, eid, "gliner")) == [value]


@pytest.mark.parametrize("eid,value", [("card_expiration_date", "15 December 2026"), ("passport_number", "India"), ("state_id_number", "Karnataka")])
def test_the_rule_only_concerns_the_model_a_regex_span_is_untouched(eid, value):
    t = f"x {value} y"
    assert kept(t, sp(t, value, eid, "regex")) == [value]
