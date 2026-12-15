"""Tests for the 7 Dec cleanup: regex precompile, name-list rescan skip, /api/entities yaml write."""
import asyncio
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import app as app_mod
from config import AppConfig, Config
from models.schemas import DetectedSpan
from pipeline.ner_layer import NerLayer
from pipeline.pattern_layer import PatternLayer, _compiled

ROOT = Path(__file__).resolve().parents[2]
CFG = AppConfig()


# ── regex precompile ────────────────────────────────────────────────────────

def test_compiled_patterns_are_cached_with_the_old_flags():
    p = _compiled(r"\bfoo\b")
    assert _compiled(r"\bfoo\b") is p
    assert p.flags & re.IGNORECASE and p.flags & re.MULTILINE


def test_invalid_pattern_still_raises_re_error():
    with pytest.raises(re.error):
        _compiled("(unclosed")


def test_custom_patterns_still_find_an_email():
    layer = PatternLayer.__new__(PatternLayer)  # skip the Presidio/spaCy build
    layer._config = CFG
    spans = layer._run_custom_patterns("Write to jane.doe@example.com today")
    assert any(s.entity_id == "email_address" and s.text == "jane.doe@example.com" for s in spans)


# ── name-list rescan ────────────────────────────────────────────────────────

TEXT = "Agents: Kevin Brown, Hope Rivera, Wei Chen."


def _layer(calls):
    layer = NerLayer(CFG)

    def predict(chunk, labels, threshold):
        calls.append(chunk)
        return [{"text": chunk, "start": 0, "end": len(chunk), "label": labels[0], "score": 0.9}]

    layer._model = SimpleNamespace(predict_entities=predict)
    layer._device, layer._pool = "cpu", None
    return layer


def _person(text, source):
    s = TEXT.index(text)
    return DetectedSpan(text=text, start=s, end=s + len(text), entity_id="person_name",
                        display_name="Person", confidence=0.85, source=source, match_length=len(text))


def test_rescan_rechecks_each_name_only_when_person_is_selected():
    calls = []
    layer = _layer(calls)
    swallowing = _person("Kevin Brown, Hope Rivera", "ner")
    presidio = [_person("Hope Rivera", "pattern")]
    out = layer._rescan_name_lists(TEXT, [swallowing], presidio, None)
    assert [s.text for s in out] == ["Hope Rivera"] and calls == ["Hope Rivera"]


def test_rescan_skips_the_gliner_calls_when_person_not_selected():
    calls = []
    layer = _layer(calls)
    swallowing = _person("Kevin Brown, Hope Rivera", "ner")
    out = layer._rescan_name_lists(TEXT, [swallowing], [_person("Hope Rivera", "pattern")], {"email_address"})
    assert calls == []                       # no model call
    assert out == []                         # the swallowing span is still dropped, as before


def test_rescan_passes_selection_through_the_async_wrapper():
    calls = []
    layer = _layer(calls)
    asyncio.run(layer.rescan_name_lists(TEXT, [], [_person("Hope Rivera", "pattern")], {"email_address"}))
    assert calls == []


# ── POST /api/entities yaml write ───────────────────────────────────────────

@pytest.fixture
def temp_yaml(tmp_path, monkeypatch):
    dst = tmp_path / "entities_config.yaml"
    shutil.copy(ROOT / "entities_config.yaml", dst)
    monkeypatch.setattr(app_mod, "_settings", SimpleNamespace(entities_config_path=dst))
    return dst


def _req(**kw):
    base = dict(id="project_code", display_name='Project "Code": X', description="it's a: test",
                pattern=r"\bPRJ-\d{4}\b", masking_format="[PROJECT {n}]")
    return app_mod.EntityCreateRequest(**{**base, **kw})


def test_new_entity_block_loads_and_keeps_the_existing_entities(temp_yaml):
    before = len(AppConfig(settings=Config(entities_config_path=temp_yaml)).entities)
    app_mod._append_entity_to_yaml(_req())
    cfg = AppConfig(settings=Config(entities_config_path=temp_yaml))
    ent = cfg.entities_by_id["project_code"]
    assert len(cfg.entities) == before + 1
    assert ent.display_name == 'Project "Code": X' and [x.regex for x in ent.patterns] == [r"\bPRJ-\d{4}\b"]
    assert "person_name" in cfg.entities_by_id          # nothing else was disturbed


def test_pattern_with_a_single_quote_does_not_break_the_file(temp_yaml):
    app_mod._append_entity_to_yaml(_req(id="quote_code", pattern=r"it's-\d{1,8}"))
    assert AppConfig(settings=Config(entities_config_path=temp_yaml)).entities_by_id["quote_code"].patterns[0].regex == r"it's-\d{1,8}"


def test_failed_append_leaves_the_file_untouched(temp_yaml, monkeypatch):
    before = temp_yaml.read_text(encoding="utf-8")
    monkeypatch.setattr(app_mod.yaml, "safe_load", lambda *_: {"entities": [{"id": "other"}]})
    with pytest.raises(ValueError):
        app_mod._append_entity_to_yaml(_req())
    assert temp_yaml.read_text(encoding="utf-8") == before


def test_reload_calls_the_label_builder_that_exists():
    calls = []
    app_mod._app_config = SimpleNamespace(load=lambda: calls.append("load"))
    app_mod._pipeline = SimpleNamespace(ner_layer=SimpleNamespace(_build_labels=lambda: calls.append("labels")))
    try:
        asyncio.run(app_mod._reload_entity_config())
    finally:
        app_mod._app_config = CFG
        app_mod._pipeline = None
    assert calls == ["load", "labels"]
    assert hasattr(NerLayer, "_build_labels") and not hasattr(NerLayer, "_build_label_groups")


def _post(client, **kw):
    body = dict(id="project_code", display_name="Project Code", masking_format="[PROJECT {n}]")
    return client.post("/api/entities", json={**body, **kw})


def test_endpoint_rejects_an_invalid_regex_and_leaves_the_file_alone(temp_yaml, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(app_mod, "_app_config", CFG)
    monkeypatch.setattr(app_mod, "_pipeline", None)
    before = temp_yaml.read_text(encoding="utf-8")
    r = _post(TestClient(app_mod.app), pattern="(unclosed")
    assert r.status_code == 400 and "invalid regex" in r.json()["detail"]
    assert temp_yaml.read_text(encoding="utf-8") == before


def test_endpoint_accepts_a_valid_regex(temp_yaml, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(app_mod, "_app_config", CFG)
    monkeypatch.setattr(app_mod, "_pipeline", None)
    r = _post(TestClient(app_mod.app), pattern=r"PRJ-\d{4}")
    assert r.status_code == 200 and r.json()["status"] == "created"
    assert "project_code" in AppConfig(settings=Config(entities_config_path=temp_yaml)).entities_by_id


# BM-185: the 16 patterns of review 2 that hung stdlib re although the count lint passed them
AMBIGUOUS = [r"(?:a{1,256}){1,8}c", r"(?:a{1,32}){1,32}c", r"(?:a{1,4}){1,256}c", r"(?:a|aa){1,1000}c", r"(?:a|a){1,1000}c", r"(?:\d\d?){1,500}x",
             r"\w{1,16384}\w{1,16384}x", r"[a-z]{1,4096}\s{0,4}[a-z]{1,4096}@", r"(?:\S{1,2}\s?){1,500}#",
             r"(?:[^,]{0,64},?){1,16}$", r"(?:[\wÀ-ɏ]{1,2}){1,512}#", r"(?>(?:a{1,64}){1,64})b", r"(?<=x)(?:a{1,32}){1,32}c",
             r"(?:(a)|b){1,64}(?(1)c|d){1,64}e", r"(a{1,30})\1{1,30}z"]


@pytest.mark.parametrize("pattern", AMBIGUOUS)
def test_endpoint_refuses_an_ambiguous_pattern(pattern, temp_yaml, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(app_mod, "_app_config", CFG)
    monkeypatch.setattr(app_mod, "_pipeline", None)
    before = temp_yaml.read_text(encoding="utf-8")
    assert _post(TestClient(app_mod.app), pattern=pattern).status_code == 400
    assert temp_yaml.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("pattern", AMBIGUOUS)
def test_yaml_load_refuses_an_ambiguous_pattern(pattern, tmp_path):
    from exceptions import ConfigValidationError
    path = tmp_path / "e.yaml"
    import yaml
    path.write_text(yaml.safe_dump({"entities": [{"id": "e1", "display_name": "E1", "patterns": [pattern], "masking": {"strategy": "redact", "format": "[E {n}]"}}]}), encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        AppConfig(settings=Config(entities_config_path=path))
