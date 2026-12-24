"""one setting (MODEL_PROFILE) switches the main model between the urchade fine-tune (production, default) and the NVIDIA fine-tune,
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


def test_default_profile_is_nvidia_with_141_entities(tmp_path):
    w = tmp_path / "w"; w.mkdir()
    active = mp.activate({"NVIDIA_MODEL_PATH": str(w)})            # no MODEL_PROFILE / MODEL_MODE: the default profile
    assert active.profile.name == "nvidia" and active.settings.fine_tuned_model_path == str(w)
    assert len(AppConfig(settings=active.settings).entities) == 141


def test_default_profile_without_nvidia_weights_stops_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(mp, "REPO_ROOT", tmp_path)                           # a checkout without weights
    with pytest.raises(ConfigValidationError, match="NVIDIA_MODEL_PATH"):   # never a silent fallback to another model
        mp.activate({})


def test_urchade_stays_available_by_name():
    active = mp.activate({"MODEL_PROFILE": "urchade"})
    assert active.profile.name == "urchade" and len(AppConfig(settings=active.settings).entities) == 105


def test_nvidia_profile_sets_model_threshold_and_141_entities(tmp_path):
    active = mp.activate(_env(tmp_path))
    s = active.settings
    assert active.profile.name == "nvidia" and s.fine_tuned_model_path == str(tmp_path / "w") and s.gliner_threshold == 0.3
    assert len(AppConfig(settings=s).entities) == 141
    assert active.base_entities_path == Config().entities_config_path           # the file the 105 live in, not the merged copy


def test_each_model_has_its_own_threshold_setting(tmp_path):
    assert mp.activate(_env(tmp_path, NVIDIA_THRESHOLD="0.5")).settings.gliner_threshold == 0.5
    assert mp.activate(_env(tmp_path, GLINER_THRESHOLD="0.35")).settings.gliner_threshold == 0.3       # urchade's cut-off, set in production
    assert mp.activate({"MODEL_PROFILE": "urchade", "GLINER_THRESHOLD": "0.4"}).settings.gliner_threshold == 0.4


def test_one_switch_picks_the_model_and_its_design(tmp_path):
    design = lambda **env: mp.activate(mp.apply_mode({"NVIDIA_MODEL_PATH": str(tmp_path), **env})).settings.mask_design
    assert design() == design(MODEL_MODE="nvidia") == "proposed" and design(MODEL_MODE="urchade") == "current"
    assert design(MODEL_MODE="nvidia", MASK_DESIGN="current") == "current" and design(MODEL_MODE="urchade", MASK_DESIGN="proposed") == "proposed"


def test_weights_folder_and_s3_folder_of_each_model():
    production = {"FINE_TUNED_MODEL_PATH": "models/pii_gliner", "S3_MODEL_PREFIX": "models/pii_gliner"}      # what the pod has today
    assert mp.weights_source({**production, "MODEL_MODE": "nvidia"}) == ("models/pii_gliner_nvidia", "models/pii_gliner_nvidia")
    assert mp.weights_source({**production, "MODEL_MODE": "urchade"}) == mp.weights_source({"MODEL_MODE": "urchade"}) == ("models/pii_gliner", "models/pii_gliner")
    assert mp.weights_source({"NVIDIA_MODEL_PATH": "/w/new", "NVIDIA_S3_MODEL_PREFIX": "models/new"}) == ("/w/new", "models/new")


def test_unknown_profile_fails_and_lists_the_valid_ones(tmp_path):
    with pytest.raises(ConfigValidationError, match=r"MODEL_PROFILE 'bogus'.*nvidia.*urchade"):
        mp.activate({"MODEL_PROFILE": "bogus"})


def test_nvidia_without_weights_setting_fails_at_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(mp, "REPO_ROOT", tmp_path)
    with pytest.raises(ConfigValidationError, match="NVIDIA_MODEL_PATH"):
        mp.activate({"MODEL_PROFILE": "nvidia"})
    with pytest.raises(ConfigValidationError, match="NVIDIA_MODEL_PATH"):
        mp.activate({"MODEL_PROFILE": "nvidia", "NVIDIA_MODEL_PATH": str(tmp_path / "nope")})


def test_every_added_entity_has_a_pattern_or_an_explained_reason():
    doc = [e for e in yaml.safe_load((REPO / "entities_config.yaml").read_text())["entities"] if "nvidia" in e.get("profiles", []) and e.get("enabled", True)]      # disabled ones are the untrained compliance kinds, checked in test_compliance_entities.py
    assert len(doc) == 36
    no_regex = {e["id"] for e in doc if not e.get("patterns")}
    assert no_regex == {"first_name", "last_name", "occupation_title", "political_view", "medical_condition", "medical_procedure"}   # open vocabulary: model only


def test_every_added_pattern_compiles_and_has_no_catastrophic_backtracking():
    hostile = ("a1 " * 20000) + ("-" * 5000) + ("A" * 20000) + ("1 2 3 4 " * 5000)
    for e in [e for e in yaml.safe_load((REPO / "entities_config.yaml").read_text())["entities"] if "nvidia" in e.get("profiles", [])]:
        for p in e.get("patterns", []):
            p = p if isinstance(p, str) else p["regex"]          # a pattern may be a mapping with per-pattern options
            rx = re.compile(p, re.IGNORECASE | re.MULTILINE)
            t = time.perf_counter(); list(rx.finditer(hostile))
            assert time.perf_counter() - t < 1.0, (e["id"], p[:60])


@pytest.fixture(scope="module")
def layer(tmp_path_factory):
    d = tmp_path_factory.mktemp("prof")
    return PatternLayer(AppConfig(settings=mp.activate(_env(d)).settings))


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
    ids = {e.id for e in AppConfig(settings=mp.activate({"MODEL_PROFILE": "urchade"}).settings).entities}
    assert "crypto_wallet_address" not in ids


def test_health_reports_the_active_profile(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    active = mp.activate(_env(tmp_path))
    monkeypatch.setattr(app_module, "_active", active); monkeypatch.setattr(app_module, "_app_config", AppConfig(settings=active.settings))
    assert TestClient(app_module.app).get("/health").json()["model_profile"] == "nvidia"


def test_creating_an_entity_works_under_any_profile_and_writes_the_one_entities_file(monkeypatch, tmp_path):
    """There is one entities file now, so the old 409 (the running list was a merged temp copy) is gone. The test writes to a COPY."""
    import shutil
    from fastapi.testclient import TestClient
    copy = tmp_path / "entities_config.yaml"; shutil.copy(REPO / "entities_config.yaml", copy)
    active = mp.activate(_env(tmp_path))
    settings = Config(**{**vars(active.settings), "entities_config_path": copy})
    monkeypatch.setattr(app_module, "_active", active); monkeypatch.setattr(app_module, "_settings", settings)
    monkeypatch.setattr(app_module, "_app_config", AppConfig(settings=settings))
    monkeypatch.setattr(app_module, "_pipeline", None)          # another test may leave a stub pipeline behind; the endpoint reloads the real one
    r = TestClient(app_module.app).post("/api/entities", json={"id": "my_thing", "display_name": "My thing"})
    assert r.status_code < 300, r.text
    assert "my_thing" in [e["id"] for e in yaml.safe_load(copy.read_text())["entities"]]
    assert "my_thing" not in (REPO / "entities_config.yaml").read_text()          # the shipped file is never touched by a test


@pytest.mark.parametrize("design, regex_running", [("current", None), ("proposed", 18)])
def test_registry_reports_what_the_running_design_and_weights_use(monkeypatch, tmp_path, design, regex_running):
    """The Entity Registry page must show what runs: the weights folder, the design, and only the regexes/Presidio that design runs
    (the proposed design runs the `proof: true` regexes and no Presidio). Entities the running profile does not load are not active."""
    from fastapi.testclient import TestClient
    active = mp.activate(_env(tmp_path, MASK_DESIGN=design))
    cfg = AppConfig(settings=active.settings)
    monkeypatch.setattr(app_module, "_active", active); monkeypatch.setattr(app_module, "_settings", active.settings)
    monkeypatch.setattr(app_module, "_app_config", cfg)
    body = TestClient(app_module.app).get("/entities").json()
    rt = body["runtime"]
    assert (rt["design"], rt["model_profile"], rt["ner_model"]) == (design, "nvidia", str(tmp_path / "w"))
    ents = {e["id"]: e for e in body["entities"]}
    assert {i for i, e in ents.items() if e["is_active"]} == {e.id for e in cfg.entities}
    running = {i for i, e in ents.items() if e["pattern_runs"]}
    if design == "proposed":
        assert running == cfg.proof_ids and rt["regex_running"] == regex_running
        assert not any(e["presidio_runs"] for e in ents.values())
    else:
        assert running == {e.id for e in cfg.entities if e.patterns}
    assert rt["regex_running"] == len(running)
    assert not any(e["pattern_runs"] for e in ents.values() if not e["is_active"])


def test_page_header_names_the_running_weights_and_design_when_no_comparison(monkeypatch, tmp_path):
    """Without the Bright Shield comparison the header must not say 'side-by-side'; it names the weights folder and the design."""
    from fastapi.testclient import TestClient
    monkeypatch.setenv("MASK_DESIGN", "proposed"); monkeypatch.delenv("BRIGHT_SHIELD_BASE_URL", raising=False)
    active = mp.activate(_env(tmp_path))
    monkeypatch.setattr(app_module, "_active", active); monkeypatch.setattr(app_module, "_settings", active.settings)
    monkeypatch.setattr(app_module, "_app_config", AppConfig(settings=active.settings))
    sub = TestClient(app_module.app).get("/api/config").json()["comparison_subtitle"]
    assert "Side-by-side" not in sub and "w" in sub.split("weights ")[1] and "proposed design" in sub


def test_names_are_first_and_last_name_unless_person_is_asked_for():
    names = {"person_name", "first_name", "last_name"}
    cfg = AppConfig(settings=Config(model_profile="nvidia"))
    assert cfg.detection_ids(None) & names == {"first_name", "last_name"}
    assert cfg.detection_ids(frozenset({"person_name"})) & names == {"person_name"}
    assert cfg.detection_ids(frozenset({"first_name", "last_name"})) & names == {"first_name", "last_name"}


def test_a_model_without_first_and_last_name_still_hides_persons():
    cfg = AppConfig(settings=Config(model_profile="urchade"))
    assert "first_name" not in cfg.entities_by_id
    assert cfg.detection_ids(None) is None or "person_name" in cfg.detection_ids(None)
