"""Replay rows: Nemotron rows kept under NVIDIA's own 55 label names so fine-tuning does not make the model forget them (D4).
Run: .venv/bin/python -m pytest tests/test_replay_rows.py -q"""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
from build_dataset import BuildError, build, load_config  # noqa: E402

V3 = ROOT / "tests/fixtures/dataset_recipe_small.yaml"
SAMPLES = ROOT / "tests/fixtures/nemotron_tierA_sample.jsonl"
pytestmark = pytest.mark.skipif(not SAMPLES.is_file(), reason="training sample is git-ignored and not present")
LABELS = ROOT / "train/dataset/data/nvidia_labels.yaml"
SMALL = {"paths": {"nemotron_train": str(SAMPLES)},
         "quotas": {"single_per_entity": 6, "multi_entity_docs": 100, "long_documents": 20, "disambiguation_per_template": 3,
                    "value_frame_per_entity": 3, "nemotron_rows": 60,
                    "single_per_entity_overrides": {"sexual_orientation": 6, "medical_condition": 6, "medical_procedure": 6, "marital_status": 6}},
         "negatives": {"min_fraction": 0.01, "max_fraction": 0.6, "keyword_without_value_per_entity": 3, "composed_sentences": 100, "mixed_pii_with_keyword": 50},
         "dev": {"min_dev_rows": 50, "single_per_entity_dev": 2},
         "new_entities": {"min_train_rows": 5, "nemotron_per_label_quota": 5, "name_rows": {"train": 100, "dev": 20},
                          "overlap": {"per_template_train": 3, "per_template_dev": 1},
                          "replay": {"rows": 250, "per_label_quota": 3, "min_rows_per_label": 0}}}

# the real v3 config boosts 78 entities with mined negatives; small fixtures set them all back to the test value
SMALL["negatives"]["keyword_without_value_overrides"] = {k: 3 for k in load_config(V3)["negatives"]["keyword_without_value_overrides"]}

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("rp")
    manifest = build(load_config(V3, SMALL), out)
    load = lambda n: [json.loads(l) for l in (out / n).read_text(encoding="utf-8").splitlines()]
    return out, manifest, load("train.jsonl"), load("dev.jsonl")


def test_label_file_is_exactly_nvidias_55_unique_names():
    labels = yaml.safe_load(LABELS.read_text(encoding="utf-8"))["labels"]
    assert len(labels) == 55 == len(set(labels))
    assert {"first_name", "last_name", "email", "company_name", "credit_debit_card", "blood_type"} <= set(labels)
    assert not {"name", "address", "person", "iban"} & set(labels)


def test_replay_rows_exist_in_train_and_dev_and_use_native_ids(built):
    _, _, train, dev = built
    for rows in (train, dev):
        rp = [r for r in rows if r["source"] == "replay"]
        assert rp
        assert all(i.startswith("nv:") for r in rp for _, _, i in r["spans"])
    assert not any(i.startswith("nv:") for r in train + dev if r["source"] != "replay" for _, _, i in r["spans"])


def test_gliner_files_carry_native_label_names_next_to_our_own(built):
    out, _, _, _ = built
    labels = {l for g in json.loads((out / "train_gliner.json").read_text(encoding="utf-8")) for _, _, l in g["ner"]}
    assert {"first_name", "company_name", "email", "credit_debit_card"} <= labels          # NVIDIA's own wording (replay)
    assert {"person full name", "email address"} <= labels or "email address" in labels     # ours (production wording)
    assert not any(l.startswith("nv:") for l in labels)


def test_replay_does_not_change_the_105_plus_36_entity_count_and_is_reported(built):
    _, manifest, _, _ = built
    assert manifest["entities_covered"] == manifest["entities_expected"] == 142  # 141 + biometric_identifier (a training-only label): a training label only, not in the production yaml
    rp = manifest["replay"]
    assert rp["rows"]["train"] > 0 and rp["labels_covered"] >= 40 and rp["labels_expected"] == 55


def test_replay_rows_never_repeat_a_text_used_elsewhere(built):
    _, _, train, dev = built
    texts = Counter(r["text"] for r in train + dev)
    assert max(texts.values()) == 1


def test_a_label_below_its_replay_floor_fails_the_build(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["new_entities"]["replay"]["min_rows_per_label"] = 10_000
    with pytest.raises(BuildError, match="replay"):
        build(load_config(V3, over), tmp_path / "o")


def test_replay_can_be_switched_off(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["new_entities"]["replay"] = {"rows": 0}
    out = tmp_path / "o"
    manifest = build(load_config(V3, over), out)
    assert not any(json.loads(l)["source"] == "replay" for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines())
    assert manifest["replay"] is None


def test_guard_gate_counts_generated_sources_only_when_external_sources_are_listed():
    from build_dataset import generated_drop_fraction
    rows = [{"source": "single"}] * 90 + [{"source": "replay"}] * 10
    drops = {"single:value": 10, "replay:value": 500, "nemotron:shares": 300}
    assert generated_drop_fraction(rows, drops, []) == pytest.approx(810 / 910)          # v2 behaviour: everything counts
    assert generated_drop_fraction(rows, drops, ["nemotron", "replay"]) == pytest.approx(10 / 100)
    assert generated_drop_fraction([], {}, ["replay"]) == 0.0


def test_a_generator_that_copies_test_data_still_fails_the_build_even_with_external_sources_listed():
    from build_dataset import generated_drop_fraction
    assert generated_drop_fraction([{"source": "multi"}] * 50, {"multi:value": 50}, ["nemotron", "replay"]) == 0.5


def test_labels_listed_as_width_limited_are_exempt_from_the_replay_floor_but_still_reported(tmp_path):
    over = json.loads(json.dumps(SMALL))
    all_labels = yaml.safe_load(LABELS.read_text(encoding="utf-8"))["labels"]
    over["new_entities"]["replay"].update({"min_rows_per_label": 10_000, "width_limited_labels": all_labels})
    manifest = build(load_config(V3, over), tmp_path / "o")
    assert manifest["replay"]["labels_covered"] >= 40 and manifest["replay"]["width_limited_labels"] == sorted(all_labels)


def test_a_label_not_listed_as_width_limited_still_fails_its_floor(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["new_entities"]["replay"].update({"min_rows_per_label": 10_000, "width_limited_labels": ["url"]})
    with pytest.raises(BuildError, match="replay"):
        build(load_config(V3, over), tmp_path / "o")
