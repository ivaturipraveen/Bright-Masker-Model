"""train_v3 builder integration (T2 names, T3 Tier A): a small real build with the v3 config extension.
Checks the invariants the owner relies on: new labels present with the right wording, name rows and Nemotron rows in both labelling
modes, train/dev contexts disjoint, determinism, production entity file untouched, v2 recipe unchanged.
Run: .venv/bin/python -m pytest tests/test_build_v3.py -q  (about 1 minute)"""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml
from faker import Faker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train" / "dataset"))
from build_dataset import BuildError, build, load_config  # noqa: E402
from name_rows import SHAPES, context_pools, name_row_ctx  # noqa: E402
from new_entities import load_registry  # noqa: E402

V3 = ROOT / "train/dataset/config_v3.yaml"
SAMPLES = ROOT / "tests/fixtures/nemotron_tierA_sample.jsonl"
SMALL = {"paths": {"nemotron_train": str(SAMPLES)},
         "quotas": {"single_per_entity": 6, "multi_entity_docs": 300, "long_documents": 60, "disambiguation_per_template": 3,
                    "value_frame_per_entity": 3, "nemotron_rows": 400},
         "negatives": {"min_fraction": 0.05, "max_fraction": 0.6, "keyword_without_value_per_entity": 3, "composed_sentences": 200, "mixed_pii_with_keyword": 100},
         "dev": {"min_dev_rows": 100, "single_per_entity_dev": 2},
         "new_entities": {"min_train_rows": 10, "nemotron_per_label_quota": 12, "name_rows": {"train": 300, "dev": 60}, "replay": {"rows": 0}}}
TIER_A_N = [e["id"] for e in load_registry(ROOT / "train/dataset/new_entities.yaml") if e["tier"] in ("A", "N")]
TIER_B = [e["id"] for e in load_registry(ROOT / "train/dataset/new_entities.yaml") if e["tier"] == "B"]
REG = {e["id"]: e for e in load_registry(ROOT / "train/dataset/new_entities.yaml")}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v3")
    manifest = build(load_config(V3, SMALL), out)
    load = lambda n: [json.loads(l) for l in (out / n).read_text(encoding="utf-8").splitlines()]
    return out, manifest, load("train.jsonl"), load("dev.jsonl")


def test_config_extends_the_v2_recipe_and_overrides_version():
    c = load_config(V3)
    base = load_config(ROOT / "train/dataset/config.yaml")
    assert c["version"] == "train_v3" and base["version"] == "train_v2"
    assert c["quotas"]["single_per_entity"] == base["quotas"]["single_per_entity"]      # inherited
    assert c["paths"]["out_dir"] == "train/data/train_v3" and "extends" not in c


def test_every_tier_a_and_name_entity_appears_in_train_with_its_registry_label(built):
    out, manifest, train, dev = built
    per = Counter(i for r in train for _, _, i in r["spans"])
    for eid in TIER_A_N:
        assert per[eid] >= 10, f"{eid}: {per[eid]} train rows"
    gl = json.loads((out / "train_gliner.json").read_text(encoding="utf-8"))
    labels = {l for g in gl for _, _, l in g["ner"]}
    for eid in TIER_A_N:
        assert REG[eid]["gliner_label"] in labels
    assert manifest["entities_expected"] == 105 + len(TIER_A_N) + len(TIER_B)


def test_name_rows_exist_in_both_modes_and_only_use_name_labels(built):
    _, _, train, dev = built
    rows = [r for r in train if r["source"] == "names"]
    assert len(rows) >= 250
    modes = Counter("parts" if any(i == "first_name" for _, _, i in r["spans"]) else "full" for r in rows)
    assert modes["parts"] > 50 and modes["full"] > 50
    assert {i for r in rows for _, _, i in r["spans"]} <= {"first_name", "last_name", "person_name"}
    assert {r["group"] for r in train if r["source"] == "names"}.isdisjoint({r["group"] for r in dev if r["source"] == "names"})


def test_nemotron_name_rows_use_both_labelling_modes(built):
    _, _, train, _ = built
    ids = Counter(i for r in train if r["source"] == "nemotron" for _, _, i in r["spans"])
    assert ids["first_name"] > 0 and ids["last_name"] > 0 and ids["person_name"] > 0


def test_national_id_comes_from_international_rows(built):
    _, _, train, dev = built
    assert any(i == "national_id" for r in train + dev if r["source"] == "nemotron" for _, _, i in r["spans"])


def test_no_row_has_overlapping_spans_or_unknown_ids(built):
    _, _, train, dev = built
    known = set(TIER_A_N) | set(TIER_B) | {e["id"] for e in yaml.safe_load((ROOT / "entities_config.yaml").read_text())["entities"]}
    for r in train + dev:
        last = -1
        for s, e, i in sorted(r["spans"]):
            assert s >= last and i in known, (r["id"], i)
            last = e


def test_production_entity_file_is_not_modified_by_a_build(tmp_path):
    before = hashlib.sha256((ROOT / "entities_config.yaml").read_bytes()).hexdigest()
    build(load_config(V3, SMALL), tmp_path / "o")
    assert hashlib.sha256((ROOT / "entities_config.yaml").read_bytes()).hexdigest() == before


def test_rebuild_is_byte_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build(load_config(V3, SMALL), a)
    build(load_config(V3, SMALL), b)
    for n in ("train.jsonl", "dev.jsonl", "train_gliner.json", "dev_gliner.json"):
        assert (a / n).read_bytes() == (b / n).read_bytes(), n


def test_a_new_entity_below_its_floor_fails_the_build(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["new_entities"]["min_train_rows"] = 10_000_000
    with pytest.raises(BuildError, match="below"):
        build(load_config(V3, over), tmp_path / "o")


def test_unknown_tier_in_config_is_rejected(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["new_entities"]["include_tiers"] = ["Z"]
    with pytest.raises(BuildError):
        build(load_config(V3, over), tmp_path / "o")


def test_context_pools_split_every_shape_and_never_share_a_context():
    tr, dev = context_pools(0.25, random.Random(1))
    for shape in SHAPES:
        assert tr[shape] and dev[shape] and not set(tr[shape]) & set(dev[shape])


def test_name_row_ctx_uses_only_the_given_pool():
    tr, dev = context_pools(0.25, random.Random(1))
    rng, fake = random.Random(2), Faker("en_US")
    fake.seed_instance(2)
    for _ in range(200):
        text, spans, shape, ctx = name_row_ctx(rng, fake, "full", dev)
        assert ctx in dev[shape] and ctx not in tr[shape]


def test_closed_vocabulary_entity_cannot_reach_a_large_single_quota_without_an_override(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["quotas"]["single_per_entity"] = 300           # sexual_orientation has 10 values x 9 templates = 90 distinct rows
    over["quotas"]["single_per_entity_overrides"] = {"sexual_orientation": 300}      # undo the v3 config's own override
    with pytest.raises(BuildError, match="sexual_orientation"):
        build(load_config(V3, over), tmp_path / "o")


def test_single_quota_override_applies_to_that_entity_only(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["quotas"]["single_per_entity"] = 300
    over["quotas"]["single_per_entity_overrides"] = {"sexual_orientation": 40}
    over["new_entities"]["min_train_rows"] = 10
    over["dev"]["min_dev_rows"] = 50
    over["quotas"]["multi_entity_docs"] = 100                  # keeps the run short; only the override is under test
    over["quotas"]["long_documents"] = 20
    over["negatives"]["min_fraction"] = 0.01
    manifest = build(load_config(V3, over), tmp_path / "o")
    train = [json.loads(l) for l in (tmp_path / "o" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    singles = Counter(r["spans"][0][2] for r in train if r["source"] == "single")
    assert 30 <= singles["sexual_orientation"] <= 40 and singles["person_name"] >= 240
    assert manifest["entities_covered"] >= 105


def test_every_tier_b_entity_appears_in_train_dev_and_gliner_output_with_valid_spans(built):
    out, manifest, train, dev = built
    assert len(TIER_B) == 17
    for rows in (train, dev):
        per = Counter(i for r in rows for _, _, i in r["spans"])
        assert all(per[eid] >= 1 for eid in TIER_B), [e for e in TIER_B if not per[e]]
    labels = {l for g in json.loads((out / "train_gliner.json").read_text(encoding="utf-8")) for _, _, l in g["ner"]}
    assert {REG[e]["gliner_label"] for e in TIER_B} <= labels
    assert manifest["entities_covered"] == manifest["entities_expected"] == 141


def test_tier_b_tagged_text_is_exactly_the_generated_value_shape(built):
    _, _, train, _ = built
    cpf = [r["text"][s:e] for r in train for s, e, i in r["spans"] if i == "national_id_cpf"]
    assert cpf and all(len([c for c in v if c.isdigit()]) == 11 for v in cpf)
    imei = [r["text"][s:e] for r in train for s, e, i in r["spans"] if i == "imei"]
    assert imei and all(len([c for c in v if c.isdigit()]) == 15 for v in imei)
