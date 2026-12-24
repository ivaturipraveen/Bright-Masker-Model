"""Every entity in entities_config.yaml carries a policy tag, and entity ids and model labels are unique."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def all_entities():
    return yaml.safe_load((ROOT / "entities_config.yaml").read_text(encoding="utf-8"))["entities"]


def test_every_entity_has_at_least_one_policy_tag():
    assert [e["id"] for e in all_entities() if not e.get("policy")] == []


def test_ids_and_model_labels_stay_unique():
    es = all_entities()
    ids = [e["id"] for e in es]
    labels = [e["gliner_label"] for e in es if e.get("gliner_label")]
    assert len(ids) == len(set(ids)) and len(labels) == len(set(labels))


def test_every_entity_in_the_file_is_enabled():
    assert [e["id"] for e in all_entities() if e.get("enabled") is False] == []
