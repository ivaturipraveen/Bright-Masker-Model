"""train_v3e recipe and builder (owner policy 2026-12-14): config, leak guard that fails loudly, span filters in the Recorder, new row sources, epochs recipe.
Run: .venv/bin/python -m pytest tests/training/test_v3e_build.py -q  (about 1 minute)"""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
from build_dataset import BuildError, Recorder, build, check_no_exact_matches, load_config, _load_tests  # noqa: E402
from dataset_core import Guard  # noqa: E402
import v3e_rows  # noqa: E402

V3E = ROOT / "train/dataset/config_v3e.yaml"
V3D = ROOT / "train/dataset/config_v3d.yaml"
SAMPLES = ROOT / "tests/fixtures/nemotron_tierA_sample.jsonl"
pytestmark = pytest.mark.skipif(not SAMPLES.is_file(), reason="training sample is git-ignored and not present")


def test_config_extends_v3d_with_new_version_seed_and_out_dir():
    c, d = load_config(V3E), load_config(V3D)
    assert c["version"] == "train_v3e" and "extends" not in c
    assert c["paths"]["out_dir"] == "train/data/train_v3e" and c["seed"] != d["seed"]
    assert c["quotas"]["single_per_entity"] == d["quotas"]["single_per_entity"]          # inherited


def test_leak_guard_lists_the_current_validation_set_and_every_file_exists():
    ts = load_config(V3E)["paths"]["test_sets"]
    assert "validation_v2" not in ts                                  # the stale key of v3d points at a file that no longer exists
    assert any(Path(p).name == "validation.jsonl" for p in ts.values())
    for name, p in ts.items():
        assert (Path(p) if Path(p).is_absolute() else ROOT / p).is_file(), (name, p)
    assert len(_load_tests(load_config(V3E))) > 1000                    # it really loads rows


def test_missing_test_set_fails_loudly(tmp_path):
    cfg = {"paths": {"test_sets": {"gone": str(tmp_path / "nope.jsonl")}}}
    with pytest.raises(BuildError, match="nope.jsonl"):
        _load_tests(cfg)


def test_replace_key_swaps_a_mapping_instead_of_merging(tmp_path):
    (tmp_path / "a.yaml").write_text("paths: {sets: {x: 1, y: 2}, keep: 1}\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\npaths: {sets: {_replace: true, z: 3}}\n")
    assert load_config(tmp_path / "b.yaml")["paths"] == {"sets": {"z": 3}, "keep": 1}


def test_exact_text_match_with_a_test_row_is_refused():
    check_no_exact_matches([{"text": "hello world", "id": "a"}], [("t1", "something else", [])])
    with pytest.raises(BuildError, match="t1"):
        check_no_exact_matches([{"text": "Hello  world", "id": "a"}], [("t1", "hello world", [])])      # case / whitespace do not hide a copy


def test_guard_drops_a_short_row_that_equals_a_test_text():
    g = Guard([("t", "Rendering provider: Dr. Alice Smith.", [])], 6, 2, 8)
    assert g.reason("rendering  provider: dr. alice smith.", []) == "equals a test text"       # 5 words: no 6-gram, no long value, still a copy
    assert g.reason("Rendering provider: Dr. Alice Jones.", []) is None


def test_guard_value_rule_ignores_common_vocabulary_but_blocks_rare_values():
    tests = [(f"r{i}", f"row {i} has Christian and secret-4111-1111", ["Christian", "secret-4111-1111"] if i == 0 else ["Christian"]) for i in range(10)]
    strict = Guard(tests, 6, 2, 8)
    assert strict.reason("He is Christian", ["Christian"]) is not None
    assert strict.reason("He is Christian", ["Christian"], check_values=False) is None      # sources exempt from the value rule (Nemotron)
    relaxed = Guard(tests, 6, 2, 8, value_max_test_rows=3)
    assert relaxed.reason("He is Christian", ["Christian"]) is None             # in 10 test rows: vocabulary, not a leakable value
    assert relaxed.reason("see secret-4111-1111", ["secret-4111-1111"]) is not None


def test_recorder_removes_duration_and_date_label_spans_and_rejects_rows_left_empty():
    f = v3e_rows.SpanFilters.load([{"labels": ["time_of_day", "nv:time"], "file": ROOT / "train/dataset/duration_patterns.yaml"},
                                   {"labels": ["date_general"], "file": ROOT / "train/dataset/date_label_patterns.yaml"}])
    rec = Recorder(Guard([], 6, 2, 8), {}, 512, 12)
    rec.span_filters = f
    text = "Call at 9:30 AM, it takes 2 hours, due Expiration Date."
    spans = [(8, 15, "time_of_day"), (26, 33, "time_of_day"), (39, 54, "date_general")]
    assert rec.add("nemotron", "g", "train", text, spans)
    assert rec.rows[0]["spans"] == [[8, 15, "time_of_day"]]
    assert rec.span_dropped["nemotron"] == 2
    assert not rec.add("replay", "g", "train", "It takes 2 hours.", [(9, 16, "nv:time")])
    assert rec.fail["replay:all_spans_filtered"] == 1


def test_nvidia_recipe_v3e_is_the_old_recipe_with_two_epochs():
    new = yaml.safe_load((ROOT / "train/finetune_recipe_nvidia_v3e.yaml").read_text())
    old = yaml.safe_load((ROOT / "train/finetune_recipe_nvidia.yaml").read_text())
    assert old["common"]["epochs"] == 3 and new["common"]["epochs"] == 2
    old["common"]["epochs"] = 2
    assert new == old


# ---- a small real build ----
# the 39-row Nemotron fixture shares boilerplate with the real validation set, so the small builds use the two small fixture test sets (the real file is tested above)
SMALL = {"paths": {"nemotron_train": str(SAMPLES), "test_sets": {"_replace": True, "validation_v1": "tests/fixtures/validation_v1.jsonl", "validation_100": "tests/fixtures/validation_dataset.csv"}},
         "quotas": {"single_per_entity": 6, "multi_entity_docs": 300, "long_documents": 60, "disambiguation_per_template": 3, "value_frame_per_entity": 3, "nemotron_rows": 400,
                    "single_per_entity_overrides": {"sexual_orientation": 6, "medical_condition": 6, "medical_procedure": 6, "marital_status": 6}},
         "negatives": {"min_fraction": 0.05, "max_fraction": 0.6, "keyword_without_value_per_entity": 3, "composed_sentences": 200, "mixed_pii_with_keyword": 100},
         "dev": {"min_dev_rows": 100, "single_per_entity_dev": 2},
         "new_entities": {"min_train_rows": 10, "nemotron_per_label_quota": 12, "name_rows": {"train": 100, "dev": 20}, "overlap": {"per_template_train": 3, "per_template_dev": 1},
                          "replay": {"rows": 0}},
         "v3e": {"date_time": {"positives": {"date_general": 60, "time_of_day": 60, "date_time_stamp": 60}, "negatives": 80},
                 "weak_entities": {"negatives": 60, "positives": {"database_connection_string": 40}},
                 "name_contexts": {"train": 100, "dev": 20}}}
SMALL["negatives"]["keyword_without_value_overrides"] = {k: 3 for k in load_config(V3E)["negatives"]["keyword_without_value_overrides"]}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v3e")
    manifest = build(load_config(V3E, SMALL), out)
    load = lambda n: [json.loads(l) for l in (out / n).read_text(encoding="utf-8").splitlines()]
    return out, manifest, load("train.jsonl"), load("dev.jsonl")


def test_overlap_rows_with_dates_and_times_are_now_generated(built):
    """v3d: 14 of 52 overlap templates raised KeyError on every draw (date_general, time_of_day, date_time_stamp have no value generator), so 'Called at {t} on {d}.' never existed."""
    _, m, train, dev = built
    ids = Counter(i for r in train if r["source"] == "overlap" for _, _, i in r["spans"])
    assert ids["time_of_day"] > 0 and ids["date_general"] > 0 and ids["date_time_stamp"] > 0
    assert not any(k.startswith(("overlap_0:", "overlap_8:", "overlap_9:")) for k in m["failures"]["generator_and_template"])


def test_new_sources_exist_in_train_and_dev(built):
    _, m, train, dev = built
    for s in ("dt_pos", "dt_neg", "weak_neg", "weak_pos", "ctx_names"):
        assert m["rows_by_source"][s]["train"] > 0 and m["rows_by_source"][s]["dev"] > 0, s


def test_negative_sources_have_no_spans_and_positive_sources_the_right_labels(built):
    _, _, train, dev = built
    for r in train + dev:
        if r["source"] in ("dt_neg", "weak_neg"):
            assert r["spans"] == []
        elif r["source"] == "dt_pos":
            assert {i for _, _, i in r["spans"]} <= {"date_general", "time_of_day", "date_time_stamp"}
        elif r["source"] == "weak_pos":
            assert {i for _, _, i in r["spans"]} == {"database_connection_string"}
        elif r["source"] == "ctx_names":
            assert {i for _, _, i in r["spans"]} <= {"first_name", "last_name"}


def test_no_duration_or_date_label_span_survives_in_any_row(built):
    _, _, train, dev = built
    f = v3e_rows.SpanFilters.load([{"labels": ["time_of_day", "nv:time"], "file": ROOT / "train/dataset/duration_patterns.yaml"},
                                   {"labels": ["date_general", "nv:date"], "file": ROOT / "train/dataset/date_label_patterns.yaml"}])
    n = 0
    for r in train + dev:
        for s, e, i in r["spans"]:
            n += 1
            assert not f.drops(i, r["text"][s:e]), (r["source"], i, r["text"][s:e])
    assert n > 0


def test_train_and_dev_groups_never_share_a_frame(built):
    _, _, train, dev = built
    new = ("dt_pos", "dt_neg", "weak_neg", "weak_pos", "ctx_names")
    assert {r["group"] for r in train if r["source"] in new}.isdisjoint({r["group"] for r in dev if r["source"] in new})


def test_manifest_reports_the_leak_guard_and_filters(built):
    _, m, train, dev = built
    lg = m["leak_guard"]
    assert lg["exact_text_matches"] == 0 and lg["test_rows"] > 100 and lg["ngram_drops"] >= 0
    assert "span_filters" in m and set(m["span_filters"]) >= {"spans_dropped", "rows_rejected_all_spans_filtered"}


def test_negative_sources_carry_explicit_negative_labels_for_the_weak_entities(built):
    out, _, train, _ = built
    gl = json.loads((out / "train_gliner.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: g for r, g in zip(train, gl)}
    weak = [by_id[r["id"]] for r in train if r["source"] == "weak_neg"]
    assert weak and all({"occupation or job title", "employment status", "unique identifier"} <= set(g["ner_negatives"]) for g in weak)


def test_ngram_rule_can_skip_test_rows_copied_from_nemotron(tmp_path):
    f = tmp_path / "v.jsonl"
    boiler = "Education level: Bachelor's degree and the applicant lives in a quiet town"
    f.write_text(json.dumps({"id": "a", "source": "nemotron", "text": boiler, "spans": []}) + "\n"
                 + json.dumps({"id": "b", "source": "synthetic", "text": "Totally different words appear in this second sentence here", "spans": []}) + "\n")
    cfg = {"paths": {"test_sets": {"v": str(f)}}}
    assert len(_load_tests(cfg)) == 2 and [t[0] for t in _load_tests(cfg, {"nemotron"})] == ["b"]
    near = boiler + " as well"            # not an exact copy: only the 6-gram rule can see it
    assert Guard(_load_tests(cfg), 6, 2, 8).reason(near, []) is not None
    assert Guard(_load_tests(cfg), 6, 2, 8, ngram_tests=_load_tests(cfg, {"nemotron"})).reason(near, []) is None
    with pytest.raises(BuildError):
        check_no_exact_matches([{"id": "x", "text": boiler}], _load_tests(cfg))        # an exact copy is still refused whatever its source
