"""Overlap rows (T6): confusable neighbours (date vs date of birth, national vs state id, token kinds) and names inside identifiers
(BM-064). Spec is data (train/dataset/new_overlap.yaml). Run: .venv/bin/python -m pytest tests/test_overlap_rows.py -q"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml
from faker import Faker

ROOT = Path(__file__).resolve().parents[2]
from build_dataset import build, load_config  # noqa: E402
from new_entities import load_registry  # noqa: E402
from overlap_rows import OverlapError, load_overlap, named_generators  # noqa: E402

SPEC = ROOT / "train/dataset/new_overlap.yaml"
V3 = ROOT / "train/dataset/config_v3.yaml"
SAMPLES = ROOT / "tests/fixtures/nemotron_tierA_sample.jsonl"
pytestmark = pytest.mark.skipif(not SAMPLES.is_file(), reason="training sample is git-ignored and not present")
PROD = {e["id"] for e in yaml.safe_load((ROOT / "entities_config.yaml").read_text())["entities"]}
KNOWN = PROD | {e["id"] for e in load_registry(ROOT / "train/dataset/new_entities.yaml")}


def test_spec_loads_and_every_entity_id_is_known():
    items = load_overlap(SPEC, KNOWN)
    assert len(items) >= 30
    for it in items:
        keys = set(re.findall(r"\{(\w+)\}", it["template"]))
        assert keys == set(it["entities"]) and len(keys) >= 1, it["template"]


def test_every_confusable_family_has_templates():
    ids = Counter(e["id"] for it in load_overlap(SPEC, KNOWN) for e in it["entities"].values())
    for must in ("date_of_birth", "date_general", "clinical_date", "national_id", "state_id_number", "passport_number", "visa_number",
                 "cookie_session_token", "access_token", "imei", "device_identifier", "device_serial_number", "email_address",
                 "social_media_handle", "person_name", "first_name", "last_name", "crypto_wallet_address", "bank_account_number"):
        assert ids[must] >= 2, must


def test_each_identifier_with_a_name_inside_has_the_name_in_the_value_and_no_name_span():
    items = load_overlap(SPEC, KNOWN)
    named = [it for it in items if any(e.get("gen") for e in it["entities"].values())]
    assert len(named) >= 8
    gens = named_generators(Faker("en_US"), random.Random(3))
    assert {"name_email", "name_username", "name_handle", "name_url"} <= set(gens)
    for _ in range(100):
        v = gens["name_email"]()
        assert re.fullmatch(r"[\w.+-]+@[\w.-]+\.\w+", v) and re.search(r"[A-Za-z]{3,}", v.split("@")[0])
        assert gens["name_handle"]().startswith("@")


@pytest.mark.parametrize("bad,msg", [
    ({"template": "x {a}", "entities": {"a": {"id": "no_such_entity"}}}, "unknown"),
    ({"template": "x {a} {b}", "entities": {"a": {"id": "date_of_birth"}}}, "placeholders"),
    ({"template": "x {a}", "entities": {"a": {"id": "date_of_birth", "gen": "nope"}}}, "generator"),
    ({"template": "no placeholder", "entities": {}}, "placeholders")])
def test_bad_specs_are_rejected(tmp_path, bad, msg):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"templates": [bad]}))
    with pytest.raises(OverlapError, match=msg):
        load_overlap(p, KNOWN)


SMALL = {"paths": {"nemotron_train": str(SAMPLES)},
         "quotas": {"single_per_entity": 6, "multi_entity_docs": 100, "long_documents": 20, "disambiguation_per_template": 3,
                    "value_frame_per_entity": 3, "nemotron_rows": 200, "single_per_entity_overrides": {"sexual_orientation": 6, "medical_condition": 6, "medical_procedure": 6, "marital_status": 6}},
         "negatives": {"min_fraction": 0.01, "max_fraction": 0.6, "keyword_without_value_per_entity": 3, "composed_sentences": 100, "mixed_pii_with_keyword": 50},
         "dev": {"min_dev_rows": 50, "single_per_entity_dev": 2},
         "new_entities": {"min_train_rows": 5, "nemotron_per_label_quota": 12, "name_rows": {"train": 100, "dev": 20},
                          "overlap": {"per_template_train": 6, "per_template_dev": 2}, "replay": {"rows": 0}}}

# the real v3 config boosts 78 entities with mined negatives (T8); small fixtures set them all back to the test value
SMALL["negatives"]["keyword_without_value_overrides"] = {k: 3 for k in load_config(V3)["negatives"]["keyword_without_value_overrides"]}

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("ov")
    manifest = build(load_config(V3, SMALL), out)
    load = lambda n: [json.loads(l) for l in (out / n).read_text(encoding="utf-8").splitlines()]
    return manifest, load("train.jsonl"), load("dev.jsonl")


def test_build_adds_overlap_rows_in_train_and_dev_with_disjoint_templates(built):
    _, train, dev = built
    tr = {r["group"] for r in train if r["source"] == "overlap"}
    dv = {r["group"] for r in dev if r["source"] == "overlap"}
    assert tr and dv and not tr & dv


def test_overlap_rows_hold_the_tagged_values_exactly_and_mostly_two_labels(built):
    _, train, _ = built
    rows = [r for r in train if r["source"] == "overlap"]
    assert len(rows) >= 100
    multi = sum(1 for r in rows if len({i for _, _, i in r["spans"]}) >= 2)
    assert multi / len(rows) > 0.5
    for r in rows[:300]:
        for s, e, i in r["spans"]:
            assert r["text"][s:e].strip() == r["text"][s:e] and e > s


def test_a_name_inside_an_email_is_one_email_span_not_name_spans(built):
    _, train, _ = built
    hit = [r for r in train if r["source"] == "overlap" and any(i == "email_address" and re.search(r"[a-z]{3,}", r["text"][s:e].split("@")[0]) for s, e, i in r["spans"])]
    assert hit
    for r in hit:
        email = [(s, e) for s, e, i in r["spans"] if i == "email_address"]
        for s, e, i in r["spans"]:
            if i in ("person_name", "first_name", "last_name"):
                assert not any(es <= s < ee for es, ee in email), r["text"]


def test_overlap_can_be_switched_off_in_config(tmp_path):
    over = json.loads(json.dumps(SMALL))
    over["new_entities"]["overlap"] = {"per_template_train": 0, "per_template_dev": 0}
    out = tmp_path / "o"
    build(load_config(V3, over), out)
    assert not any(json.loads(l)["source"] == "overlap" for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines())


def test_keyword_negative_override_adds_rows_for_that_entity_only(tmp_path):
    """T8: entities the model falsely fires on (mined) get more 'keyword present, value absent' negatives, via config data."""
    base = json.loads(json.dumps(SMALL))
    base["new_entities"]["overlap"] = {"per_template_train": 0, "per_template_dev": 0}
    plain, boosted = tmp_path / "a", tmp_path / "b"
    build(load_config(V3, base), plain)
    over = json.loads(json.dumps(base))
    over["negatives"]["keyword_without_value_overrides"]["ssn"] = 12
    build(load_config(V3, over), boosted)
    count = lambda d, e: sum(1 for l in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()
                             if json.loads(l)["source"] == "neg_keyword" and json.loads(l)["group"].startswith(e + ":"))
    assert count(boosted, "ssn") > count(plain, "ssn")
    assert count(boosted, "email_address") == count(plain, "email_address")
