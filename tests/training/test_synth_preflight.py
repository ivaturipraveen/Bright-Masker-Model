"""Pre-flight gate (train/synth/preflight.py): a clean dataset passes; each injected defect is caught. Real engine output, no mocks.
Run: .venv/bin/python -m pytest tests/training/test_synth_preflight.py -q -p no:cacheprovider"""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train" / "synth"))
import engine  # noqa: E402
import preflight  # noqa: E402

CAT = engine.load_catalog()
LOCAL_CFG = ROOT / "models" / "pii_gliner_nvidia" / "gliner_config.json"
pytestmark = pytest.mark.skipif(not LOCAL_CFG.exists(), reason="limits come from the local model config; no network in tests")
ENTS = ["password", "access_token", "recovery_code", "crypto_wallet_address", "medical_record_number", "health_plan_beneficiary_number", "employee_id",
        "date_of_birth", "clinical_date", "date_general", "first_name", "last_name", "ip_address", "street_address"]
GROUPS = [g for g in CAT["contrast"]["groups"] if g["id"] in ("secrets", "dates", "health_ids", "name_parts")]


@pytest.fixture(scope="module")
def limits():
    return engine.resolve_limits(CAT)[:2]


@pytest.fixture(scope="module")
def base(limits):
    rows = engine.SynthEngine(21, limits, entities=ENTS).generate(25)[0]
    return rows


@pytest.fixture()
def cfg():
    c = preflight.load_gate()
    c.update(min_rows=5, min_distinct_frames=5, min_distinct_cues=3, balance={"min_ratio": 0.01, "max_ratio": 100.0}, min_group_shared_shapes=1,
             value_variety={"ratio": 0.05, "cap": 5})
    return c


def run(rows, cfg, limits, required=ENTS, groups=GROUPS):
    return preflight.check(rows, cfg, required, limits, groups)


def kinds(rep):
    return {e["check"] for e in rep["errors"]}


def test_clean_dataset_passes(base, cfg, limits):
    rep = run(base, cfg, limits)
    assert rep["errors"] == [], rep["errors"][:3]
    assert set(rep["entities"]) == set(ENTS) and rep["totals"]["rows"] == len(base)


def test_offset_drift_is_caught(base, cfg, limits):
    rows = copy.deepcopy(base)
    r = next(r for r in rows if r["spans"])
    r["spans"][0][0] += 1
    r["spans"][0][1] += 1
    assert kinds(run(rows, cfg, limits)) & {"span_text", "alignment", "span_offsets", "span_padded"}


def test_text_edit_after_generation_is_caught(base, cfg, limits):
    rows = copy.deepcopy(base)
    r = next(r for r in rows if r["spans"])
    r["text"] = "X" + r["text"]                                  # every offset now drifts by one
    assert "span_text" in kinds(run(rows, cfg, limits))


def test_overlap_is_caught(base, cfg, limits):
    rows = copy.deepcopy(base)
    r = next(r for r in rows if len(r["spans"]) >= 2)
    s, e, i = r["spans"][0]
    r["spans"][1] = [s, e, "password"]
    r["meta"]["span_text"][1] = r["text"][s:e]
    assert "overlap" in kinds(run(rows, cfg, limits))


def test_over_length_row_is_caught(base, cfg, limits):
    rows = copy.deepcopy(base)
    r = next(r for r in rows if r["spans"])
    r["text"] = r["text"] + (" word" * (limits[0] + 5))
    assert "max_len" in kinds(run(rows, cfg, limits))


def test_collision_same_surface_same_context_two_labels(base, cfg, limits):
    rows = copy.deepcopy(base)
    r = next(r for r in rows if len(r["spans"]) >= 1 and r["spans"][0][2] == "password")
    twin = copy.deepcopy(r)
    twin["id"] = "twin"
    twin["spans"][0][2] = "access_token"                          # same text, same context, another label
    rows.append(twin)
    rep = run(rows, cfg, limits)
    assert "collision" in kinds(rep)


def test_same_surface_under_different_contexts_is_allowed(cfg, limits):
    a = {"id": "a", "text": "The password is Zx81!qLm9", "spans": [[16, 25, "password"]], "meta": {"units": [["password", "f1", "c1"]]}}
    b = {"id": "b", "text": "The api token is Zx81!qLm9", "spans": [[17, 26, "access_token"]], "meta": {"units": [["access_token", "f2", "c2"]]}}
    rep = preflight.check([a, b], cfg, ["password", "access_token"], limits, [])
    assert "collision" not in kinds(rep)


def test_too_few_frames_is_caught(base, cfg, limits):
    cfg["min_distinct_frames"] = 10 ** 6
    rep = run(base, cfg, limits)
    assert {e["entity"] for e in rep["errors"] if e["check"] == "min_distinct_frames"} == set(ENTS)


def test_too_few_rows_missing_entity_is_caught(base, cfg, limits):
    rep = run(base, cfg, limits, required=ENTS + ["blood_type"])
    assert any(e["check"] == "min_rows" and e["entity"] == "blood_type" for e in rep["errors"])


def test_label_imbalance_is_caught(base, cfg, limits):
    cfg["balance"] = {"min_ratio": 0.9, "max_ratio": 1.1}
    assert "balance" in kinds(run(base, cfg, limits))


def test_low_value_variety_is_caught(base, cfg, limits):
    cfg["value_variety"] = {"ratio": 1.01, "cap": 10 ** 6}
    rep = run(base, cfg, limits)
    assert "value_variety" in kinds(rep)


def test_contrast_group_without_shared_shape_is_caught(cfg, limits):
    rows = [{"id": "a", "text": "Password: abcdefgh", "spans": [[10, 18, "password"]], "meta": {"units": [["password", "f", "c"]]}},
            {"id": "b", "text": "Token: 12345678", "spans": [[7, 15, "access_token"]], "meta": {"units": [["access_token", "f", "c"]]}}]
    g = [{"id": "g", "members": ["password", "access_token"]}]
    assert "contrast_group" in kinds(preflight.check(rows, cfg, ["password", "access_token"], limits, g))


def test_shared_cue_is_caught(base, cfg, limits, monkeypatch):
    cat = engine.load_catalog()
    cat["entities"]["password"]["cues"].append(cat["entities"]["username"]["cues"][0])
    monkeypatch.setattr(preflight.engine, "load_catalog", lambda *a, **k: cat)
    rep = run(base, cfg, limits)
    assert any(e["check"] == "shared_cue" and "username" in e["detail"] for e in rep["errors"]), rep["errors"][:3]


def test_cleaning_that_changes_a_tagged_value_is_caught(cfg, limits):
    text = "The password is **secret** ."
    s = text.index("**secret**")
    r = {"id": "clean-bad", "text": text, "spans": [[s, s + len("**secret**"), "password"]],
         "meta": {"units": [["password", "form", "password"]], "span_text": ["**secret**"]}}
    rep = preflight.check([r], cfg, ["password"], limits, [])
    assert "cleaning" in kinds(rep), rep["errors"]


def test_no_negatives_is_caught(base, cfg, limits):
    rows = copy.deepcopy(base)
    for r in rows:
        r["meta"]["negative_passages"] = 0
    assert "negatives" in kinds(run(rows, cfg, limits))


def test_cli_exit_codes_and_json(tmp_path, base, limits):
    d = tmp_path / "ds"
    d.mkdir()
    (d / "synth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base))
    out = tmp_path / "rep.json"
    args = ["--data", str(d), "--json", str(out), "--entities", ",".join(ENTS), "--set", "min_rows=5", "--set", "min_distinct_frames=5",
            "--set", "min_distinct_cues=3", "--set", "balance={min_ratio: 0.01, max_ratio: 100}", "--set", "value_variety={ratio: 0.05, cap: 5}"]
    assert preflight.main(args) == 0
    assert json.loads(out.read_text())["errors"] == []
    assert preflight.main(args[:-2] + ["--set", "min_rows=100000"]) == 1
