"""P2 slice 1 (draft, outside the repo until the P1a gate ends): context-required entities fall back, never vanish.
Move to Bright-Masker-Model/tests/test_p2_card_context.py when the live repo is free. Written test-first: all red before the change.
"""
import os
import sys

import pytest

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
E = CFG.entities_by_id
M = SpanMerger()


def sp(text, full, entity_id, conf=0.99, source="ner", detector="gliner"):
    s = full.index(text)
    return DetectedSpan(text=text, start=s, end=s + len(text), entity_id=entity_id, display_name=entity_id,
                        confidence=conf, source=source, match_length=len(text), detector=detector)


def labels(spans, text):
    return [(s.text, s.entity_id) for s in M.merge_all(spans, E, text)]


def both(text, name):
    # GLiNER multi-label: the same span arrives under both labels at ~1.0 (RC1)
    return [sp(name, text, "card_holder_name", 1.0), sp(name, text, "person_name", 1.0)]


# ---- yaml carries the rule, no hardcoding --------------------------------------------------------
def test_yaml_declares_context_requirement_for_card_holder_name():
    c = E["card_holder_name"]
    assert c.requires_context and c.fallback_entity == "person_name"
    assert "person_name" in E and not E["person_name"].requires_context


def test_yaml_fallback_target_exists_and_is_not_itself_context_gated():
    for e in E.values():
        if e.fallback_entity:
            assert e.fallback_entity in E and not E[e.fallback_entity].requires_context


# ---- the decision ---------------------------------------------------------------------------------
@pytest.mark.parametrize("text,name", [
    ("Sofia Zhang-Ng called about the appointment on Tuesday.", "Sofia Zhang-Ng"),
    ("Please ask Daniel Okafor to call back.", "Daniel Okafor"),
])
def test_plain_name_without_card_words_is_person_name(text, name):
    assert labels(both(text, name), text) == [(name, "person_name")]


@pytest.mark.parametrize("text,name", [
    ("Cardholder: Maria Gonzalez, card ending 4242.", "Maria Gonzalez"),
    ("Name on card: Wei Chen", "Wei Chen"),
    ("The debit card was issued to Priya Raman last week.", "Priya Raman"),
])
def test_name_tied_to_a_bank_card_is_card_holder_name(text, name):
    assert labels(both(text, name), text) == [(name, "card_holder_name")]


def test_card_holder_only_candidate_without_context_is_relabelled_not_dropped():
    t = "Sofia Zhang-Ng called about the appointment."
    assert labels([sp("Sofia Zhang-Ng", t, "card_holder_name", 0.95)], t) == [("Sofia Zhang-Ng", "person_name")]


def test_card_words_must_be_whole_words():
    t = "Discardholder Maria Gonzalez was seen."          # 'cardholder' only as a suffix of another word
    assert labels(both(t, "Maria Gonzalez"), t) == [("Maria Gonzalez", "person_name")]


def test_card_word_far_away_does_not_count():
    t = "Cardholder. " + "x " * 60 + "Sofia Zhang-Ng arrived."
    assert labels(both(t, "Sofia Zhang-Ng"), t) == [("Sofia Zhang-Ng", "person_name")]


def test_never_leaks_the_value_in_any_case():
    for t, n in [("Hi Bo Li.", "Bo Li"), ("Cardholder Bo Li.", "Bo Li"), ("", "")]:
        if not n:
            assert M.merge_all([], E, t) == []
            continue
        assert any(s.text == n for s in M.merge_all(both(t, n), E, t))


def test_unicode_names_and_idempotence():
    t = "Cardholder: Zoë Ångström paid."
    once = M.merge_all(both(t, "Zoë Ångström"), E, t)
    assert [(s.text, s.entity_id) for s in once] == [("Zoë Ångström", "card_holder_name")]
    assert M.merge_all(once, E, t) == once


def test_order_of_input_does_not_change_the_result():
    t = "Cardholder: Maria Gonzalez."
    a = labels(both(t, "Maria Gonzalez"), t)
    b = labels(list(reversed(both(t, "Maria Gonzalez"))), t)
    assert a == b


def test_without_text_there_is_no_evidence_so_nothing_is_relabelled():
    t = "Sofia Zhang-Ng"
    out = M.merge_all([sp("Sofia Zhang-Ng", t, "card_holder_name", 0.95)], E, "")
    assert [s.entity_id for s in out] == ["card_holder_name"]


def test_pattern_spans_are_never_relabelled_by_the_context_rule():
    t = "Sofia Zhang-Ng called."
    s = sp("Sofia Zhang-Ng", t, "card_holder_name", 1.0, source="pattern", detector="regex")
    assert [x.entity_id for x in M.merge_all([s], E, t)] == ["card_holder_name"]


def test_fallback_entity_inactive_keeps_the_original_label():
    import copy
    e2 = {k: v for k, v in E.items() if k != "person_name"}
    t = "Sofia Zhang-Ng called."
    out = M.merge_all([sp("Sofia Zhang-Ng", t, "card_holder_name", 0.95)], e2, t)
    assert [x.entity_id for x in out] == ["card_holder_name"]


# ---- config validation fails fast -------------------------------------------------------------------
def _yaml_with(tmp_path, **changes):
    import yaml
    from pathlib import Path
    data = yaml.safe_load((Path(__file__).resolve().parents[3] / "entities_config.yaml").read_text(encoding="utf-8"))
    for ent in data["entities"]:
        if ent["id"] == "card_holder_name":
            ent.update(changes)
    p = tmp_path / "e.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


@pytest.mark.parametrize("changes,why", [
    ({"fallback_entity": "no_such_entity"}, "unknown fallback"),
    ({"fallback_entity": "card_holder_name"}, "fallback is itself"),
    ({"fallback_entity": "person_name", "requires_context": []}, "fallback without context words"),
])
def test_bad_fallback_config_fails_at_load(tmp_path, changes, why):
    from exceptions import ConfigValidationError
    with pytest.raises(ConfigValidationError):
        AppConfig(entities_config_path=_yaml_with(tmp_path, **changes))


def test_fallback_pointing_at_a_gated_entity_fails_at_load(tmp_path):
    import yaml
    from exceptions import ConfigValidationError
    p = _yaml_with(tmp_path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    for ent in data["entities"]:
        if ent["id"] == "person_name":
            ent["requires_context"] = ["x"]
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        AppConfig(entities_config_path=p)
