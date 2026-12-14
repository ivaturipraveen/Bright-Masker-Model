"""BM-081/BM-077: an entity can distrust a detector that works ALONE (`distrust_alone`), unless the value still has the
shape of a proper name (`distrust_unless: proper_name_shape`). Measured: Presidio's spaCy model alone is wrong for
organization_name 312 times in 321 and for city_name 64 in 66; dropping every such span lost 11 gold values on v1
(a person's name tagged as an organization was its only cover = a leak), but dropping only the values that are not
proper-name shaped (INFO, card_on_file, DEA) removes about 200 false masks and risks one."""
import os
import sys

import pytest
from pydantic import ValidationError

from config import AppConfig, EntityConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
E = CFG.entities_by_id
M = SpanMerger()
T = "Statement issued by Northwind Holdings on Monday."


def sp(value, entity, detector, source=None, text=T):
    s = text.index(value)
    src = source or ("pattern" if detector == "regex" else "ner")
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity, display_name=entity, confidence=0.9,
                        source=src, match_length=len(value), detector=detector)


def kept(spans, text=T):
    return [(s.text, s.entity_id) for s in M.merge_all(spans, E, text)]


def test_yaml_declares_the_distrust():
    for ent in ("organization_name", "city_name"):
        assert E[ent].distrust_alone == ["presidio"] and E[ent].distrust_unless == "proper_name_shape"
    assert not E["person_name"].distrust_alone          # lone Presidio person names are right 62 of 103 times


@pytest.mark.parametrize("value", ["INFO", "card_on_file", "DEA", "ok"])
def test_lone_presidio_organization_that_is_not_name_shaped_is_dropped_whatever_its_source_tag(value):
    t = f"Log level {value} written."
    for source in ("ner", "pattern"):
        assert kept([sp(value, "organization_name", "presidio", source, t)], t) == []


@pytest.mark.parametrize("value", ["Northwind Holdings", "Siu", "William"])
def test_lone_presidio_value_with_a_proper_name_shape_is_kept_as_cover(value):
    """A person's name that spaCy called an organization may be the ONLY cover of that value: never drop it."""
    t = f"Reviewed by {value} today."
    assert kept([sp(value, "organization_name", "presidio", text=t)], t) == [(value, "organization_name")]


def test_presidio_organization_agreed_by_gliner_is_kept():
    out = kept([sp("Northwind Holdings", "organization_name", "presidio"),
                sp("Northwind Holdings", "organization_name", "gliner")])
    assert out == [("Northwind Holdings", "organization_name")]


def test_agreement_may_come_from_an_overlapping_span_of_another_extent():
    t = "Statement issued by Northwind Holdings Inc. on Monday."
    out = kept([sp("Northwind Holdings", "organization_name", "presidio", text=t),
                sp("Northwind Holdings Inc.", "organization_name", "gliner", text=t)], t)
    assert [x[1] for x in out] == ["organization_name"]


def test_lone_gliner_or_regex_organization_is_kept():
    assert kept([sp("Northwind Holdings", "organization_name", "gliner")]) == [("Northwind Holdings", "organization_name")]
    assert kept([sp("Northwind Holdings", "organization_name", "regex")]) == [("Northwind Holdings", "organization_name")]


def test_other_entities_from_presidio_alone_are_untouched():
    t = "Reviewed by Marcus Webb today."
    assert kept([sp("Marcus Webb", "person_name", "presidio", text=t)], t) == [("Marcus Webb", "person_name")]


def test_agreement_must_be_on_the_same_entity():
    t = "Closed on mon_day."
    out = kept([sp("mon_day", "organization_name", "presidio", text=t), sp("mon_day", "transaction_id", "gliner", text=t)], t)
    assert out == [("mon_day", "transaction_id")]


def test_competing_label_survives_when_the_lone_candidate_is_dropped():
    t = "Closed on mon_day."
    out = kept([sp("mon_day", "city_name", "presidio", text=t), sp("mon_day", "transaction_id", "gliner", text=t)], t)
    assert out == [("mon_day", "transaction_id")]


def test_order_independent_and_idempotent():
    t = "Closed on mon_day."
    a, b = sp("mon_day", "organization_name", "presidio", text=t), sp("mon_day", "transaction_id", "gliner", text=t)
    assert kept([a, b], t) == kept([b, a], t) == [("mon_day", "transaction_id")]


def test_unknown_detector_name_is_rejected_at_load():
    with pytest.raises(ValidationError):
        EntityConfig(id="x", display_name="x", distrust_alone=["spacy"])


@pytest.mark.parametrize("value,ok", [("Northwind Holdings", True), ("Siu", True), ("O'Brien Group", True), ("INFO", False),
                                      ("card_on_file", False), ("DEA", False), ("ok", False), ("Card_On_File", False),
                                      ("", False)])
def test_proper_name_shape(value, ok):
    from pipeline.validators import VALIDATORS
    assert VALIDATORS["proper_name_shape"](value) is ok


# ---- lone GLiNER: entities where it was never right alone on v1+v2 (chosen on v1/v2 only; v3 was not used to choose)
GLINER_ALONE = ["physical_characteristics", "clinical_date", "confidential", "signature", "zipcode"]


@pytest.mark.parametrize("entity", GLINER_ALONE)
def test_yaml_distrusts_a_lone_gliner_for_these_entities(entity):
    assert E[entity].distrust_alone == ["gliner"] and E[entity].distrust_unless is None


@pytest.mark.parametrize("entity", GLINER_ALONE)
def test_lone_gliner_span_is_dropped_but_agreement_keeps_it(entity):
    t = "Noted: tall_item value."
    lone = sp("tall_item", entity, "gliner", text=t)
    assert kept([lone], t) == []
    assert kept([lone, sp("tall_item", entity, "regex", text=t)], t) == [("tall_item", entity)]
