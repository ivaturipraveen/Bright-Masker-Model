"""BM-139: a second model (the NVIDIA fine-tune) runs next to the main one so the UI can show both side by side. Off unless SECOND_MODEL_PATH is set."""
import pytest
import yaml
from fastapi.testclient import TestClient

import app as app_module
import second_model as sm
from config import AppConfig, Config
from exceptions import ConfigValidationError
from models.schemas import PipelineOutput, ProcessingStats

REPO = sm.REPO_ROOT


def _env(tmp_path, **kw):
    weights = tmp_path / "w"; weights.mkdir(exist_ok=True)
    env = {"SECOND_MODEL_PATH": str(weights), "SECOND_MODEL_THRESHOLD": "0.3"}; env.update(kw); return env


def test_disabled_when_the_model_path_is_not_set():
    assert sm.SecondModelSettings.from_env({}) is None
    assert sm.SecondModelSettings.from_env({"SECOND_MODEL_PATH": "  "}) is None


def test_reads_every_value_from_the_environment(tmp_path):
    s = sm.SecondModelSettings.from_env(_env(tmp_path, SECOND_MODEL_NAME="N", SECOND_MODEL_BADGE="B", SECOND_MODEL_DESC="D"))
    assert (s.threshold, s.name, s.badge, s.desc) == (0.3, "N", "B", "D") and s.model_path.is_dir()
    assert s.extra_entities_path == REPO / "entities_extra_nvidia.yaml"          # default is anchored to the repo, not the start folder


@pytest.mark.parametrize("bad", ["", "abc", "-0.1", "1.5"])
def test_a_missing_or_invalid_threshold_fails_at_startup(tmp_path, bad):
    env = _env(tmp_path, SECOND_MODEL_THRESHOLD=bad)
    with pytest.raises(ConfigValidationError, match="SECOND_MODEL_THRESHOLD"):
        sm.SecondModelSettings.from_env(env)


def test_a_missing_weights_folder_fails_at_startup(tmp_path):
    with pytest.raises(ConfigValidationError, match="SECOND_MODEL_PATH"):
        sm.SecondModelSettings.from_env({"SECOND_MODEL_PATH": str(tmp_path / "nope"), "SECOND_MODEL_THRESHOLD": "0.3"})


def test_merged_config_is_the_base_plus_the_added_entities(tmp_path):
    out = sm.merged_entities_file(REPO / "entities_config.yaml", REPO / "entities_extra_nvidia.yaml", tmp_path)
    cfg = AppConfig(settings=Config(entities_config_path=str(out)))
    base = AppConfig(settings=Config())
    assert len(cfg.entities) == len(base.entities) + 36 and len(base.entities) == 105
    assert {"first_name", "last_name", "date_general", "national_id_cnpj"} <= set(cfg.entities_by_id)
    assert cfg.gliner_label_to_entity_id["first name"] == "first_name"
    assert len(cfg.gliner_label_to_entity_id) == 141                 # one model label per entity, no clashes


def test_an_added_entity_that_already_exists_is_rejected(tmp_path):
    extra = tmp_path / "x.yaml"; extra.write_text(yaml.safe_dump({"entities": [{"id": "person_name", "display_name": "P", "gliner_label": "p", "masking": {"strategy": "redact", "format": "[P {n}]"}}]}))
    with pytest.raises(ConfigValidationError, match="person_name"):
        sm.merged_entities_file(REPO / "entities_config.yaml", extra, tmp_path)


class _Stub:
    """Stands in for PiiMaskingPipeline: returns one fixed result, records the text it was given."""
    def __init__(self): self.seen = []
    async def process(self, text, progress_queue=None, entity_ids=None):
        self.seen.append((text, entity_ids))
        return PipelineOutput(original_text=text, masked_text="[X]", detected_spans=[], masked_spans=[],
                              stats=ProcessingStats(total_ms=1, pattern_ms=1, ner_ms=1, spans_pattern=0, spans_ner=0, spans_total=0, language="en"))


@pytest.fixture
def client(monkeypatch, tmp_path):
    settings = sm.SecondModelSettings.from_env(_env(tmp_path, SECOND_MODEL_NAME="NVIDIA", SECOND_MODEL_BADGE="NVIDIA · local", SECOND_MODEL_DESC="141 entity types"))
    out = sm.merged_entities_file(REPO / "entities_config.yaml", REPO / "entities_extra_nvidia.yaml", tmp_path)
    stub = _Stub()
    monkeypatch.setattr(app_module, "_second", sm.SecondModel(settings=settings, config=AppConfig(settings=Config(entities_config_path=str(out), gliner_threshold=settings.threshold)), pipeline=stub))
    monkeypatch.setattr(app_module, "_settings", Config())
    monkeypatch.setattr(app_module, "_app_config", AppConfig(settings=Config()))
    return TestClient(app_module.app), stub                          # no `with`: the lifespan (model loading) is not run


def test_second_mask_returns_the_same_shape_as_mask(client):
    c, stub = client
    r = c.post("/second/mask", json={"text": "Call me maybe"})
    assert r.status_code == 200 and set(r.json()) == {"masked_text", "original_text", "spans", "stats", "response_time_ms"}
    assert stub.seen == [("Call me maybe", None)]


def test_second_mask_validates_ids_against_its_own_entity_list(client):
    c, stub = client
    assert c.post("/second/mask", json={"text": "x y", "entity_ids": ["first_name"]}).status_code == 200      # exists only in the second config
    assert c.post("/second/mask", json={"text": "x y", "entity_ids": ["nope"]}).status_code == 400


def test_second_mask_rejects_empty_text_and_oversize_text(client, monkeypatch):
    c, _ = client
    assert c.post("/second/mask", json={"text": "   "}).status_code == 400
    monkeypatch.setattr(app_module, "_max_text_chars", lambda: 5)
    assert c.post("/second/mask", json={"text": "123456"}).status_code == 413


def test_second_mask_is_unavailable_when_the_second_model_is_off(monkeypatch):
    monkeypatch.setattr(app_module, "_second", None)
    assert TestClient(app_module.app).post("/second/mask", json={"text": "hello"}).status_code == 503
    assert TestClient(app_module.app).get("/second/health").status_code == 503


def test_second_health_reports_model_and_entities(client):
    c, _ = client
    j = c.get("/second/health").json()
    assert j["status"] == "ok" and j["entities_loaded"] == 141 and j["ner_threshold"] == 0.3


def test_api_config_points_the_second_panel_at_the_second_model(client):
    c, _ = client
    j = c.get("/api/config").json()
    assert j["comparison_enabled"] is True and j["remote_mask_path"] == "/second/mask" and j["remote_health_path"] == "/second/health"
    assert (j["remote_model_name"], j["remote_model_badge"]) == ("NVIDIA", "NVIDIA · local")


def test_api_config_keeps_the_bright_shield_paths_when_the_second_model_is_off(monkeypatch):
    monkeypatch.setattr(app_module, "_second", None); monkeypatch.setattr(app_module, "_settings", Config())
    j = TestClient(app_module.app).get("/api/config").json()
    assert j["comparison_enabled"] is False and j["remote_mask_path"].endswith("/mask")


def test_default_labels_come_from_the_weights_folder_not_from_code(tmp_path):
    """No vendor or model name is fixed in the code: with no label settings the panel is named after the weights folder."""
    s = sm.SecondModelSettings.from_env(_env(tmp_path))
    assert s.name == "w" and s.badge == "w · local" and s.main_name == "" and s.main_badge == ""
