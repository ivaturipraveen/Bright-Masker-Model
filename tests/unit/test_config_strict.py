"""B9 (BM-154): the unused confidence thresholds and label_blocklist are gone, and any stale or misspelled yaml key stops the start
with a clear message instead of being ignored."""
import shutil

import pytest
import yaml

import app as app_mod
from config import DEFAULT_ENTITIES_CONFIG, AppConfig, Config, EntityConfig, GlobalConfig
from exceptions import ConfigValidationError


def load_with(tmp_path, mutate):
    doc = yaml.safe_load(DEFAULT_ENTITIES_CONFIG.read_text(encoding="utf-8"))
    mutate(doc)
    path = tmp_path / "entities.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return AppConfig(settings=Config(entities_config_path=path))


def test_shipped_yaml_has_no_dead_threshold_keys():
    doc = yaml.safe_load(DEFAULT_ENTITIES_CONFIG.read_text(encoding="utf-8"))
    assert "default_confidence_threshold" not in doc["global"] and "label_blocklist" not in doc["global"]
    assert [e["id"] for e in doc["entities"] if "confidence_threshold" in e] == []


def test_confidence_threshold_key_is_rejected_at_startup(tmp_path):
    with pytest.raises(ConfigValidationError, match="confidence_threshold"):
        load_with(tmp_path, lambda d: d["entities"][0].update(confidence_threshold=0.5))


@pytest.mark.parametrize("key", ["default_confidence_threshold", "label_blocklist", "not_a_key"])
def test_unknown_global_key_fails_fast(tmp_path, key):
    with pytest.raises(ConfigValidationError, match=key):
        load_with(tmp_path, lambda d: d["global"].update({key: 1}))


def test_unknown_entity_key_fails_fast(tmp_path):
    with pytest.raises(ConfigValidationError, match="typo_key"):
        load_with(tmp_path, lambda d: d["entities"][0].update(typo_key=1))


def test_config_has_no_confidence_threshold_api():
    assert "confidence_threshold" not in EntityConfig.model_fields
    assert not hasattr(AppConfig, "get_confidence_threshold")
    assert "default_confidence_threshold" not in GlobalConfig.model_fields


def test_entities_api_has_no_confidence_threshold(monkeypatch):
    monkeypatch.setattr(app_mod, "_app_config", AppConfig())
    monkeypatch.setattr(app_mod, "_settings", Config())
    reg = app_mod._load_entity_registry()
    assert reg["entities"] and all("confidence_threshold" not in e for e in reg["entities"])
    assert "confidence_threshold" not in app_mod.EntityCreateRequest.model_fields


def test_created_entity_block_has_no_threshold_and_loads(tmp_path, monkeypatch):
    from types import SimpleNamespace
    dst = tmp_path / "entities_config.yaml"; shutil.copy(DEFAULT_ENTITIES_CONFIG, dst)
    monkeypatch.setattr(app_mod, "_settings", SimpleNamespace(entities_config_path=dst))
    app_mod._append_entity_to_yaml(app_mod.EntityCreateRequest(id="ticket_code", display_name="Ticket code", pattern=r"\bTK-\d{4}\b"))
    assert "confidence_threshold" not in dst.read_text(encoding="utf-8")
    assert "ticket_code" in AppConfig(settings=Config(entities_config_path=dst)).entities_by_id


def test_static_ui_does_not_use_the_threshold():
    html = (DEFAULT_ENTITIES_CONFIG.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "confidence_threshold" not in html and "fThreshold" not in html
