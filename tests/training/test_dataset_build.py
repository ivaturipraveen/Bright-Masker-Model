"""Integration test of train/dataset/build_dataset.py: a small real build (real generators, a 300-row sample of real Nemotron train rows,
real test-data guard) must satisfy the recipe's invariants. Run: .venv/bin/python -m pytest tests/test_dataset_build.py -q  (about 1 minute)"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from build_dataset import ROOT, BuildError, _model_limits, _read_nemotron, build, load_config, verify_dataset  # noqa: E402
from dataset_core import tokenize  # noqa: E402

CFG = ROOT / "tests/fixtures/dataset_recipe_base.yaml"
SAMPLE = ROOT / "tests/fixtures/nemotron_train_sample.jsonl"
SMALL = {"paths": {"nemotron_train": str(SAMPLE)}, "quotas": {"single_per_entity": 6, "multi_entity_docs": 300, "long_documents": 60, "disambiguation_per_template": 3, "value_frame_per_entity": 3,
                    "nemotron_rows": 150},
         "negatives": {"min_fraction": 0.1, "max_fraction": 0.6, "keyword_without_value_per_entity": 3, "composed_sentences": 200, "mixed_pii_with_keyword": 100},
         "dev": {"min_dev_rows": 100, "single_per_entity_dev": 2}}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2")
    manifest = build(load_config(CFG, SMALL), out)
    load = lambda n: [json.loads(l) for l in (out / n).read_text(encoding="utf-8").splitlines()]
    return out, manifest, load("train.jsonl"), load("dev.jsonl")


def test_every_span_lands_on_inference_token_boundaries(built):
    _, _, train, dev = built
    for r in train + dev:
        starts = {s for _, s, _ in tokenize(r["text"])}
        ends = {e for _, _, e in tokenize(r["text"])}
        for s, e, _ in r["spans"]:
            assert s in starts and e in ends and r["text"][s:e].strip() == r["text"][s:e]


def test_gliner_records_decode_to_the_tagged_text(built):
    out, _, train, _ = built
    gl = json.loads((out / "train_gliner.json").read_text(encoding="utf-8"))
    assert len(gl) == len(train)
    for rec, row in zip(gl[:500], train[:500]):
        toks = tokenize(row["text"])
        for (i, j, _), (s, e, _) in zip(rec["ner"], row["spans"]):
            assert (toks[i][1], toks[j][2]) == (s, e)


def test_no_row_exceeds_the_models_length_or_span_width_limits(built):
    out, m, _, _ = built
    lim = m["model_limits"]
    for x in json.loads((out / "train_gliner.json").read_text(encoding="utf-8")):
        assert len(x["tokenized_text"]) <= lim["max_len"]
        assert all(j - i + 1 <= lim["max_width"] for i, j, _ in x["ner"])


def test_all_105_entities_have_train_rows(built):
    _, m, _, _ = built
    exempt = set(load_config(CFG)["width_limited_entities"])
    assert m["entities_expected"] == 105 and m["entities_covered"] >= 105 - len(exempt)


def test_negative_share_inside_configured_band(built):
    _, m, _, _ = built
    cfg = load_config(CFG, SMALL)["negatives"]
    assert cfg["min_fraction"] <= m["negative_share_train"] <= cfg["max_fraction"]


def test_dev_uses_templates_never_seen_in_train(built):
    _, _, train, dev = built
    shared = {r["group"] for r in train} & {r["group"] for r in dev}
    assert all(g.startswith(("multi:", "mixed:", "longdoc:", "neg_fixed:", "nemotron:")) for g in shared)


def test_no_test_text_in_training_rows(built):
    _, _, train, dev = built
    v1 = {json.loads(l)["text"] for l in (ROOT / "tests/fixtures/validation_v1.jsonl").read_text(encoding="utf-8").splitlines()}
    assert not v1 & {r["text"] for r in train + dev}


def test_manifest_records_reproducibility_facts(built):
    out, m, _, _ = built
    for name, sha in m["file_sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha
    # a real commit is recorded inside a git checkout; "unknown" is the honest value in a plain export
    assert (m["masker_repo"]["commit"] != "unknown") == (ROOT / ".git").exists()
    assert "config.yaml" in m["inputs_sha256"] and m["seed"]


def test_commit_is_unknown_outside_a_git_checkout(tmp_path):
    from train.dataset.build_dataset import _git
    assert _git(tmp_path, "rev-parse", "HEAD") == "unknown"


def test_build_is_deterministic(built, tmp_path):
    _, m1, _, _ = built
    m2 = build(load_config(CFG, SMALL), tmp_path / "again")
    assert m1["file_sha256"] == m2["file_sha256"]


def test_refuses_to_overwrite_an_existing_version(built):
    out, *_ = built
    with pytest.raises(BuildError):
        build(load_config(CFG, SMALL), out)


def test_a_missing_entity_quota_fails_the_build(tmp_path):
    bad = {**SMALL, "negatives": {**SMALL["negatives"], "min_fraction": 0.9, "max_fraction": 0.95}}
    with pytest.raises(BuildError):
        build(load_config(CFG, bad), tmp_path / "bad")


def test_verify_dataset_detects_a_modified_file(built, tmp_path):
    out, *_ = built
    for f in out.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    assert verify_dataset(tmp_path) == []
    (tmp_path / "dev_gliner.json").write_text("[]", encoding="utf-8")
    assert verify_dataset(tmp_path) == ["dev_gliner.json"]


def test_model_limits_fall_back_to_the_base_model_when_the_local_config_is_missing(tmp_path, monkeypatch):
    fake = tmp_path / "gliner_config.json"
    fake.write_text(json.dumps({"max_len": 384, "max_width": 12}), encoding="utf-8")
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: str(fake))
    cfg = load_config(CFG, {"paths": {"model_config": str(tmp_path / "missing.json")}})
    assert _model_limits(cfg) == (384, 12, f"hf:{cfg['base_model']}")


def test_nemotron_parquet_and_jsonl_readers_agree(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    rows = [json.loads(l) for l in SAMPLE.read_text(encoding="utf-8").splitlines()][:20]
    table = pa.Table.from_pylist([{**r, "spans": json.dumps(r["spans"])} for r in rows])
    pq.write_table(table, tmp_path / "n.parquet")
    got = list(_read_nemotron(tmp_path / "n.parquet"))
    assert [g["uid"] for g in got] == [r["uid"] for r in rows] and [g["text"] for g in got] == [r["text"] for r in rows]


# ---- per-label floor from the previous dataset version (an earlier recipe lost 17-27% of the rows of untargeted labels) ----
def _write_prev(tmp_path, counts):
    p = tmp_path / "train.jsonl"
    rows = [{"spans": [[0, 1, lab]]} for lab, n in counts.items() for _ in range(n)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_floor_is_a_fraction_of_the_previous_version_per_label(tmp_path):
    from build_dataset import floors_from_previous
    prev = _write_prev(tmp_path, {"a": 100, "b": 10, "nv:time": 50})
    assert floors_from_previous(prev, 0.9, ["a", "b", "c"]) == {"a": 90, "b": 9}      # c absent before: no floor; replay ids are not entities


def test_the_floor_never_lowers_a_floor_that_already_exists(tmp_path):
    from build_dataset import floors_from_previous
    prev = _write_prev(tmp_path, {"a": 100})
    assert floors_from_previous(prev, 0.5, ["a"], base={"a": 80}) == {"a": 80}


def test_a_missing_previous_dataset_fails_the_build(tmp_path):
    from build_dataset import BuildError, floors_from_previous
    with pytest.raises(BuildError):
        floors_from_previous(tmp_path / "nope.jsonl", 0.9, ["a"])


def test_fraction_outside_zero_one_is_rejected(tmp_path):
    from build_dataset import BuildError, floors_from_previous
    with pytest.raises(BuildError):
        floors_from_previous(_write_prev(tmp_path, {"a": 5}), 1.5, ["a"])


def test_manifest_counts_distinct_values_per_entity(built):
    """Repetition is visible per build: how many different values each entity has in train (case ignored), next to its row count."""
    out, m, _, _ = built
    train = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    seen = {}
    for r in train:
        for s, e, i in r["spans"]:
            seen.setdefault(i, set()).add(r["text"][s:e].lower())
    d = m["distinct_values_per_entity"]
    assert all(d[i] == len(v) for i, v in seen.items() if i in d)
    assert len(m["distinct_values_min_median_max"]) == 3
