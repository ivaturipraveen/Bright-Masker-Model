"""The synthetic engine (train/synth) is a source of the dataset builder: a `synth:` block in the recipe adds rows that go through the same gates
(alignment, max_len, max_width, test-data guard, duplicates); without the block nothing changes."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from build_dataset import ROOT, Recorder, _label_sampling_max_types, build, load_config  # noqa: E402
from dataset_core import Guard  # noqa: E402

CFG = ROOT / "tests/fixtures/dataset_recipe_base.yaml"
SAMPLE = ROOT / "tests/fixtures/nemotron_train_sample.jsonl"
pytestmark = pytest.mark.skipif(not SAMPLE.is_file(), reason="training sample is git-ignored and not present")
SMALL = {"paths": {"nemotron_train": str(SAMPLE)}, "quotas": {"single_per_entity": 3, "multi_entity_docs": 60, "long_documents": 20, "disambiguation_per_template": 1, "nemotron_rows": 50},
         "negatives": {"min_fraction": 0.02, "max_fraction": 0.8, "keyword_without_value_per_entity": 1, "composed_sentences": 40, "mixed_pii_with_keyword": 20},
         "dev": {"min_dev_rows": 20, "single_per_entity_dev": 1}}


def _rows(out: Path):
    return [json.loads(l) for n in ("train.jsonl", "dev.jsonl") for l in (out / n).read_text(encoding="utf-8").splitlines()]


def test_a_synth_block_adds_synth_rows_that_obey_the_model_limits(tmp_path):
    cfg = load_config(CFG, {**SMALL, "synth": {"seed": 7, "rows_per_entity": 2}})
    manifest = build(cfg, tmp_path / "with")
    rows = _rows(tmp_path / "with")
    synth = [r for r in rows if r["source"] == "synth"]
    assert len(synth) >= 10, Counter(r["source"] for r in rows)
    assert {r["split"] for r in synth} >= {"train"}
    mx, mw = manifest["model_limits"]["max_len"], manifest["model_limits"]["max_width"]
    for r in synth:
        assert len(r["text"].split()) <= mx
        assert all(r["text"][s:e] for s, e, _ in r["spans"])
    assert manifest["sources"].get("synth", 0) == len(synth) if "sources" in manifest else True


def test_recorder_rejects_a_row_with_more_positive_types_than_the_training_recipe_allows():
    rec = Recorder(Guard([], 6, 2, 8), {}, 512, 12, max_types=2)
    assert not rec.add("synth", "g", "train", "A aa B bb C cc", [(0, 1, "a"), (2, 4, "b"), (5, 6, "c"), (7, 9, "d"), (10, 11, "e"), (12, 14, "f")])
    assert rec.fail["synth:too_many_positive_types"] == 1
    assert rec.add("synth", "g", "train", "A aa B bb", [(0, 1, "a"), (2, 4, "b")])


def test_v3j_takes_its_label_cap_from_the_finetune_recipe():
    cfg = load_config(ROOT / "train" / "configs" / "dataset.yaml")
    assert cfg["finetune_recipe"] == "train/configs/finetune.yaml"
    assert _label_sampling_max_types(cfg) == 25
    assert _label_sampling_max_types(load_config(CFG)) is None          # older recipes name no training recipe: no cap invented here


def test_without_a_synth_block_there_are_no_synth_rows(tmp_path):
    build(load_config(CFG, SMALL), tmp_path / "without")
    assert not [r for r in _rows(tmp_path / "without") if r["source"] == "synth"]
