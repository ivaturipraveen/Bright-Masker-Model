"""BM-140: one setting (MODEL_PROFILE) switches the main model between the urchade fine-tune (production, default) and the NVIDIA fine-tune,
and the regex patterns for the 36 entities added with the NVIDIA model are part of that profile only."""
import re
import time
from pathlib import Path

import pytest
import yaml

import app as app_module
import model_profile as mp
from config import AppConfig, Config
from exceptions import ConfigValidationError
from pipeline.pattern_layer import PatternLayer

REPO = Path(mp.__file__).resolve().parent


def _env(tmp_path, **kw):
    w = tmp_path / "w"; w.mkdir(exist_ok=True)
    e = {"MODEL_PROFILE": "nvidia", "NVIDIA_MODEL_PATH": str(w)}; e.update(kw); return e


def test_default_profile_is_urchade_and_changes_nothing(tmp_path):
    active = mp.activate({}, tmp_path)
    assert active.profile.name == "urchade"
    base = Config()
    assert active.settings.entities_config_path == base.entities_config_path
    assert active.settings.gliner_threshold == base.gliner_threshold and active.settings.fine_tuned_model_path == base.fine_tuned_model_path
    assert len(AppConfig(settings=active.settings).entities) == 105


def test_nvidia_profile_sets_model_threshold_and_141_entities(tmp_path):
    active = mp.activate(_env(tmp_path), tmp_path)
    s = active.settings
    assert active.profile.name == "nvidia" and s.fine_tuned_model_path == str(tmp_path / "w") and s.gliner_threshold == 0.3
    assert len(AppConfig(settings=s).entities) == 141
    assert active.base_entities_path == Config().entities_config_path           # the file the 105 live in, not the merged copy


def test_an_explicit_threshold_in_the_environment_wins(tmp_path):
    assert mp.activate(_env(tmp_path, GLINER_THRESHOLD="0.5"), tmp_path).settings.gliner_threshold == 0.5


def test_unknown_profile_fails_and_lists_the_valid_ones(tmp_path):
    with pytest.raises(ConfigValidationError, match=r"MODEL_PROFILE 'bogus'.*nvidia.*urchade"):
        mp.activate({"MODEL_PROFILE": "bogus"}, tmp_path)


def test_nvidia_without_weights_setting_fails_at_startup(tmp_path):
    with pytest.raises(ConfigValidationError, match="NVIDIA_MODEL_PATH"):
        mp.activate({"MODEL_PROFILE": "nvidia"}, tmp_path)
    with pytest.raises(ConfigValidationError, match="NVIDIA_MODEL_PATH"):
        mp.activate({"MODEL_PROFILE": "nvidia", "NVIDIA_MODEL_PATH": str(tmp_path / "nope")}, tmp_path)


def test_every_added_entity_has_a_pattern_or_an_explained_reason():
    doc = yaml.safe_load((REPO / "entities_extra_nvidia.yaml").read_text())["entities"]
    assert len(doc) == 36
    no_regex = {e["id"] for e in doc if not e.get("patterns")}
    assert no_regex == {"first_name", "last_name", "occupation_title", "political_view", "medical_condition", "medical_procedure"}   # open vocabulary: model only


def test_every_added_pattern_compiles_and_has_no_catastrophic_backtracking():
    hostile = ("a1 " * 20000) + ("-" * 5000) + ("A" * 20000) + ("1 2 3 4 " * 5000)
    for e in yaml.safe_load((REPO / "entities_extra_nvidia.yaml").read_text())["entities"]:
        for p in e.get("patterns", []):
            p = p if isinstance(p, str) else p["regex"]          # a pattern may be a mapping with per-pattern options
            rx = re.compile(p, re.IGNORECASE | re.MULTILINE)
            t = time.perf_counter(); list(rx.finditer(hostile))
            assert time.perf_counter() - t < 1.0, (e["id"], p[:60])


@pytest.fixture(scope="module")
def layer(tmp_path_factory):
    d = tmp_path_factory.mktemp("prof")
    return PatternLayer(AppConfig(settings=mp.activate(_env(d), d).settings))


@pytest.mark.parametrize("entity_id,text,value", [
    ("crypto_wallet_address", "send to 0x52908400098527886E0F7030069857D2E4169EE7 now", "0x52908400098527886E0F7030069857D2E4169EE7"),
    ("database_connection_string", "use postgres://app:s3cret@db.internal:5432/orders for it", "postgres://app:s3cret@db.internal:5432/orders"),
    ("national_id_cpf", "CPF 123.456.789-09 on file", "123.456.789-09"),
    ("national_id_cnpj", "company 12.345.678/0001-95 is listed", "12.345.678/0001-95"),
    ("access_token", "header Authorization: Bearer abcdEFGH1234abcdEFGH1234.x", "abcdEFGH1234abcdEFGH1234.x"),
    ("blood_type", "Blood type: AB positive", "AB positive"),
    ("age_value", "patient age is 47 today", "47"),
    ("customer_id", "customer ID is CUST-88213 per the ticket", "CUST-88213"),
    ("imei", "IMEI 356938035643809 was blocked", "356938035643809"),
    ("marital_status", "Marital status: divorced", "divorced"),
])
def test_added_patterns_find_the_value(layer, entity_id, text, value):
    got = [s for s in layer._run_custom_patterns(text) if s.entity_id == entity_id]
    assert any(s.text == value for s in got), [(s.entity_id, s.text) for s in layer._run_custom_patterns(text)]


def test_urchade_profile_has_none_of_the_added_patterns(tmp_path):
    ids = {e.id for e in AppConfig(settings=mp.activate({}, tmp_path).settings).entities}
    assert "crypto_wallet_address" not in ids


def test_health_reports_the_active_profile(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    active = mp.activate(_env(tmp_path), tmp_path)
    monkeypatch.setattr(app_module, "_active", active); monkeypatch.setattr(app_module, "_app_config", AppConfig(settings=active.settings))
    assert TestClient(app_module.app).get("/health").json()["model_profile"] == "nvidia"


def test_creating_entities_is_refused_while_a_merged_profile_is_active(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    active = mp.activate(_env(tmp_path), tmp_path)
    monkeypatch.setattr(app_module, "_active", active); monkeypatch.setattr(app_module, "_settings", active.settings)
    monkeypatch.setattr(app_module, "_app_config", AppConfig(settings=active.settings))
    r = TestClient(app_module.app).post("/api/entities", json={"id": "my_thing", "display_name": "My thing"})
    assert r.status_code == 409 and "profile" in r.json()["detail"]
