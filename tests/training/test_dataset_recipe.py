"""the training recipe and builder: config, leak guard that fails loudly, span filters in the Recorder, new row sources, epochs recipe.
Run: .venv/bin/python -m pytest tests/training/test_dataset_recipe.py -q  (about 1 minute)"""
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
from build_dataset import BuildError, Recorder, build, check_no_exact_matches, load_config, _load_tests, _p_abs  # noqa: E402
from dataset_core import Guard  # noqa: E402
import context_rows  # noqa: E402

RECIPE = ROOT / "train/configs/dataset.yaml"
CONTEXT = ROOT / "tests/fixtures/dataset_recipe_context.yaml"
SAMPLES = ROOT / "tests/fixtures/nemotron_tierA_sample.jsonl"
pytestmark = pytest.mark.skipif(not SAMPLES.is_file(), reason="training sample is git-ignored and not present")


def test_recipe_is_one_resolved_file_with_its_own_version_and_out_dir():
    c = load_config(RECIPE)
    assert "extends" not in c and c["version"] == "pii-141-1.0"
    assert c["paths"]["out_dir"] == "train/data/builds/pii-141-1.0" and c["seed"]


def test_leak_guard_lists_the_current_validation_set_and_every_file_exists():
    if not os.environ.get("SEALED_TEST_DIR"):
        pytest.skip("SEALED_TEST_DIR (the folder that holds the sealed set) is not set on this machine; the build itself refuses to run without it")
    cfg = load_config(RECIPE); ts = cfg["paths"]["test_sets"]
    assert any(Path(p).name == "validation.jsonl" for p in ts.values())
    for name in ts:
        assert _p_abs(cfg, name).is_file(), (name, ts[name])
    assert len(_load_tests(load_config(RECIPE))) > 1000                    # it really loads rows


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
    f = context_rows.SpanFilters.load([{"labels": ["time_of_day", "nv:time"], "file": ROOT / "train/dataset/data/duration_patterns.yaml"},
                                   {"labels": ["date_general"], "file": ROOT / "train/dataset/data/date_label_patterns.yaml"}])
    rec = Recorder(Guard([], 6, 2, 8), {}, 512, 12)
    rec.span_filters = f
    text = "Call at 9:30 AM, it takes 2 hours, due Expiration Date."
    spans = [(8, 15, "time_of_day"), (26, 33, "time_of_day"), (39, 54, "date_general")]
    assert rec.add("nemotron", "g", "train", text, spans)
    assert rec.rows[0]["spans"] == [[8, 15, "time_of_day"]]
    assert rec.span_dropped["nemotron"] == 2
    assert not rec.add("replay", "g", "train", "It takes 2 hours.", [(9, 16, "nv:time")])
    assert rec.fail["replay:all_spans_filtered"] == 1


# ---- a small real build ----
# the 39-row Nemotron fixture shares boilerplate with the real validation set, so the small builds use the two small fixture test sets (the real file is tested above)
SMALL = {"paths": {"nemotron_train": str(SAMPLES), "test_sets": {"_replace": True, "validation_v1": "tests/fixtures/validation_v1.jsonl", "validation_100": "tests/fixtures/validation_dataset.csv"}},
         "quotas": {"single_per_entity": 6, "multi_entity_docs": 300, "long_documents": 60, "disambiguation_per_template": 3, "value_frame_per_entity": 3, "nemotron_rows": 400,
                    "single_per_entity_overrides": {"sexual_orientation": 6, "medical_condition": 6, "medical_procedure": 6, "marital_status": 6}},
         "negatives": {"min_fraction": 0.05, "max_fraction": 0.6, "keyword_without_value_per_entity": 3, "composed_sentences": 200, "mixed_pii_with_keyword": 100},
         "dev": {"min_dev_rows": 100, "single_per_entity_dev": 2},
         "new_entities": {"min_train_rows": 10, "nemotron_per_label_quota": 12, "name_rows": {"train": 100, "dev": 20}, "overlap": {"per_template_train": 3, "per_template_dev": 1},
                          "replay": {"rows": 0}},
         "context_rows": {"date_time": {"positives": {"date_general": 60, "time_of_day": 60, "date_time_stamp": 60}, "negatives": 80},
                 "weak_entities": {"negatives": 60, "positives": {"database_connection_string": 40}},
                 "name_contexts": {"train": 100, "dev": 20}}}
SMALL["negatives"]["keyword_without_value_overrides"] = {k: 3 for k in load_config(CONTEXT)["negatives"]["keyword_without_value_overrides"]}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("recipe")
    manifest = build(load_config(CONTEXT, SMALL), out)
    load = lambda n: [json.loads(l) for l in (out / n).read_text(encoding="utf-8").splitlines()]
    return out, manifest, load("train.jsonl"), load("dev.jsonl")


def test_overlap_rows_with_dates_and_times_are_now_generated(built):
    """Regression: 14 of 52 overlap templates raised KeyError on every draw (date_general, time_of_day, date_time_stamp have no value generator), so 'Called at {t} on {d}.' never existed."""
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
    f = context_rows.SpanFilters.load([{"labels": ["time_of_day", "nv:time"], "file": ROOT / "train/dataset/data/duration_patterns.yaml"},
                                   {"labels": ["date_general", "nv:date"], "file": ROOT / "train/dataset/data/date_label_patterns.yaml"}])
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


def test_the_sealed_set_is_in_the_leak_guard():
    """The sealed test set lives outside the repo (never trained on, scored once); its texts and values must still be kept out of training rows."""
    assert any(Path(p).name == "validation_sealed_v1.jsonl" for p in load_config(RECIPE)["paths"]["test_sets"].values())


def test_test_set_paths_expand_environment_variables(tmp_path, monkeypatch):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps({"id": "a", "text": "Ann Lee", "spans": [{"text": "Ann"}]}) + "\n")
    monkeypatch.setenv("EVAL_HOME_FOR_TEST", str(tmp_path))
    assert _load_tests({"paths": {"test_sets": {"s": "${EVAL_HOME_FOR_TEST}/s.jsonl"}}}) == [("a", "Ann Lee", ["Ann"])]


def test_an_unset_variable_in_a_test_set_path_stops_the_build(monkeypatch):
    monkeypatch.delenv("EVAL_HOME_FOR_TEST", raising=False)
    with pytest.raises(BuildError, match="EVAL_HOME_FOR_TEST"):
        _load_tests({"paths": {"test_sets": {"s": "${EVAL_HOME_FOR_TEST}/s.jsonl"}}})


def _held(frac, want):
    from dataset_core import value_held_out
    return next(f"Zed{i}" for i in range(10000) if value_held_out(f"Zed{i}", frac) == want)


def test_recorder_drops_rows_whose_name_span_holds_a_held_out_name_from_any_source():
    """Every source (generators, Nemotron, synth) passes the Recorder, so the unseen-name hold-out is enforced there once."""
    rec = Recorder(Guard([], 6, 2, 8), {}, 512, 12)
    rec.name_holdout = (0.1, frozenset({"first_name", "person_name"}))
    out, keep = _held(0.1, True), _held(0.1, False)
    assert not rec.add("nemotron", "g", "train", f"Ask {out} Lee today.", [(4, 4 + len(out) + 4, "person_name")])
    assert rec.holdout_drops["nemotron"] == 1 and not rec.guard_drops      # not counted as contamination
    assert rec.add("nemotron", "g", "train", f"Ask {keep} Lee today.", [(4, 4 + len(keep) + 4, "person_name")])
    assert rec.add("gen", "g", "train", f"Code {out} applies.", [(5, 5 + len(out), "promo_code")])   # not a name entity: kept


def test_the_recipe_holds_out_names_for_every_name_entity():
    cfg = load_config(RECIPE)
    assert {"first_name", "last_name", "person_name"} <= set(cfg["guard"]["holdout_name_entities"])


def test_rehearsal_rows_come_from_the_starting_checkpoints_own_data_with_exact_offsets(tmp_path):
    """Continual fine-tuning (start from a checkpoint trained on older data): a sample of that older data is mixed back in
    (experience replay) so the model does not forget it. Rows go through the Recorder like every source (guards, hold-out)."""
    from build_dataset import _rehearsal
    rows = [{"tokenized_text": ["Fax:", "362-510-3404", "today"], "ner": [[1, 1, "fax number"]]},
            {"tokenized_text": ["Call", "Ann", "Lee", "now"], "ner": [[1, 2, "person full name"]]},
            {"tokenized_text": ["Odd", "thing"], "ner": [[0, 0, "not a label we train"]]}]
    (tmp_path / "t.json").write_text(json.dumps(rows))
    (tmp_path / "d.json").write_text(json.dumps([{"tokenized_text": ["Fax", "212-555-0188"], "ner": [[1, 1, "fax number"]]}]))
    cfg = {"rehearsal": {"train_file": str(tmp_path / "t.json"), "dev_file": str(tmp_path / "d.json"), "train_rows": 10, "dev_rows": 10,
                         "label_map_extra": {"person full name": "person_name"}}}
    rec = Recorder(Guard([], 6, 2, 8), {}, 512, 12)
    st = _rehearsal(cfg, rec, random.Random(1), {"fax_number": "fax number", "person_name": "person name"})
    got = {(r["split"], r["text"], tuple(tuple(s) for s in r["spans"])) for r in rec.rows}
    assert ("train", "Fax: 362-510-3404 today", ((5, 17, "fax_number"),)) in got
    assert ("train", "Call Ann Lee now", ((5, 12, "person_name"),)) in got
    assert any(sp == "dev" for sp, _, _ in got)
    assert st["unknown_label_rows"] == 1 and all(r["source"] == "rehearsal" for r in rec.rows)
