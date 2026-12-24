"""The merger's entity-id sets, word blocklists, prefix regexes and confidence floor are data (data/merger_rules.yaml), validated at load."""
from pathlib import Path

import pytest
import yaml

from config import DEFAULT_ENTITIES_CONFIG
from exceptions import ConfigValidationError
from pipeline.merger_rules import DEFAULT_PATH, RULES, load_merger_rules

GOOD = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))


def _write(tmp_path, doc):
    f = tmp_path / "rules.yaml"
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return f


def test_every_entity_id_in_the_rules_is_a_real_entity():
    ids = {e["id"] for e in yaml.safe_load(DEFAULT_ENTITIES_CONFIG.read_text(encoding="utf-8"))["entities"]}
    used = (set(RULES.name_entity_ids) | set(RULES.alpha_reject_entity_ids) | set(RULES.numeric_entity_ids) | set(RULES.label_word_entity_ids)
            | set(RULES.ner_prefix_required))
    assert not used - ids


def test_blocklists_are_lowercase_because_the_merger_lowercases_the_span():
    assert all(w == w.lower() for w in RULES.person_name_blocklist | RULES.ner_common_word_blocklist)


def test_the_prefix_gate_is_case_insensitive_and_compiled():
    assert RULES.ner_prefix_required["merchant_id"].search("mid-4471") and not RULES.ner_prefix_required["merchant_id"].search("F12345")


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("name_entity_ids"), lambda d: d.update(name_entity_ids=[]), lambda d: d.update(name_entity_ids="person_name"),
    lambda d: d.update(numeric_entity_ids=[1]), lambda d: d.update(name_wins_min_confidence=0), lambda d: d.update(name_wins_min_confidence=1.5),
    lambda d: d.update(name_wins_min_confidence=True), lambda d: d.update(ner_prefix_required={"merchant_id": "("}),
    lambda d: d.update(ner_prefix_required=["merchant_id"]), lambda d: d.update(surprise=[1]),
])
def test_a_bad_rules_file_stops_startup(tmp_path, mutate):
    doc = dict(GOOD)
    mutate(doc)
    with pytest.raises(ConfigValidationError):
        load_merger_rules(_write(tmp_path, doc))


def test_a_missing_rules_file_stops_startup(tmp_path):
    with pytest.raises(ConfigValidationError):
        load_merger_rules(tmp_path / "nope.yaml")


def test_the_shipped_file_loads_into_the_same_object_as_the_module_constant():
    again = load_merger_rules(DEFAULT_PATH)
    assert again.name_entity_ids == RULES.name_entity_ids and again.ner_common_word_blocklist == RULES.ner_common_word_blocklist
