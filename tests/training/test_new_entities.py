"""The registry of new entities for the training data (36 = Tier A 17 + Tier B 17 + name parts 2.
Policy and wording live in train/dataset/data/new_entities.yaml; train/dataset/new_entities.py only validates and loads it.
New entities are NOT added to the production config.yaml here: that would change the labels the running masker sends to the model.
Run: .venv/bin/python -m pytest tests/test_new_entities.py -q"""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
from new_entities import RegistryError, load_registry  # noqa: E402

REG = ROOT / "train/dataset/data/new_entities.yaml"
PROD = ROOT / "config.yaml"


def prod_ids_and_labels():
    ents = yaml.safe_load(PROD.read_text(encoding="utf-8"))["entities"]
    ents = [e for e in ents if not e.get("models")]      # the 105 base entities; the added ones are what this registry builds
    return {e["id"] for e in ents}, {e["gliner_label"].lower() for e in ents}


def test_counts_match_the_design():
    r = load_registry(REG)
    assert sum(e["tier"] == "A" for e in r) == 18      # 17 + biometric_identifier (a training-only label)
    assert sum(e["tier"] == "B" for e in r) == 17
    assert sorted(e["id"] for e in r if e["tier"] == "N") == ["first_name", "last_name"]   # D2: name parts, no middle name
    assert len(r) == 37      # 36 + biometric_identifier


def test_ids_and_labels_are_unique_and_do_not_collide_with_production():
    r = load_registry(REG)
    ids = [e["id"] for e in r]
    labels = [e["gliner_label"].lower() for e in r]
    assert len(set(ids)) == len(ids) and len(set(labels)) == len(labels)
    pids, plabels = prod_ids_and_labels()
    assert not set(ids) & pids, "a new id reuses a production entity id"
    assert not set(labels) & plabels, "a new label reuses a production label (two labels on one concept)"


def test_tier_a_points_at_a_nemotron_label_and_tier_b_at_a_generator():
    for e in load_registry(REG):
        if e["tier"] == "A":
            assert e["source"] == "nemotron" and e["nemotron_label"]
        elif e["tier"] == "N":
            assert e["source"] in ("nemotron", "generator")
        else:
            assert e["source"] == "generator" and e["generator"]


def test_every_entity_states_why_it_is_pii():
    for e in load_registry(REG):
        assert e["basis"].strip(), e["id"]
        assert len(e["gliner_label"].split()) <= 6, "labels stay short natural phrases"


def test_deferred_items_are_not_registered():
    ids = {e["id"] for e in load_registry(REG)}
    assert not ids & {"middle_name", "name_title", "building_number", "secondary_address", "passport_expiry_date"}


@pytest.mark.parametrize("bad", [
    {"id": "x", "tier": "C"},                      # unknown tier
    {"id": "", "tier": "A"},                       # empty id
])
def test_bad_entries_fail_loudly(tmp_path, bad):
    p = tmp_path / "r.yaml"
    p.write_text(yaml.safe_dump({"new_entities": [bad]}), encoding="utf-8")
    with pytest.raises(RegistryError):
        load_registry(p)
