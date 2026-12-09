"""Value generators and templates of the new entities (train_v3). Run: .venv/bin/python -m pytest tests/test_new_generators.py -q"""
import random
import string
import sys
from pathlib import Path

import pytest
from faker import Faker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train" / "dataset"))
from new_entities import load_registry  # noqa: E402
from new_generators import build_defs  # noqa: E402

REG = load_registry(ROOT / "train/dataset/new_entities.yaml")
WITH_GENERATOR = sorted(e["id"] for e in REG if e.get("generator") and e["tier"] in ("A", "N"))


def defs(seed=1, ids=None):
    fake = Faker("en_US")
    fake.seed_instance(seed)
    return build_defs(fake, random.Random(seed), set(ids or WITH_GENERATOR))


def test_name_parts_and_the_two_thin_tier_a_entities_have_generators():
    assert WITH_GENERATOR == ["first_name", "last_name", "sexual_orientation", "unique_id"]
    assert set(defs()) == set(WITH_GENERATOR)


@pytest.mark.parametrize("eid", WITH_GENERATOR)
def test_templates_are_usable_and_values_are_clean(eid):
    d = defs()[eid]
    assert len(d["templates"]) >= 8 and all(t.count("{value}") == 1 for t in d["templates"])
    for _ in range(300):
        v = d["generator"]()
        assert isinstance(v, str) and v and v == v.strip()


@pytest.mark.parametrize("eid", WITH_GENERATOR)
def test_values_are_deterministic_for_a_seed(eid):
    assert [defs(5)[eid]["generator"]() for _ in range(20)] == [defs(5)[eid]["generator"]() for _ in range(20)]


def test_unique_id_values_look_like_identifiers_not_words():
    g = defs()["unique_id"]["generator"]
    vals = {g() for _ in range(300)}
    assert len(vals) > 250 and all(any(c.isdigit() for c in v) for v in vals)
    assert all(set(v) <= set(string.ascii_letters + string.digits + "-_") for v in vals)


def test_sexual_orientation_uses_a_closed_list_of_plain_terms():
    g = defs()["sexual_orientation"]["generator"]
    vals = {g() for _ in range(300)}
    assert 6 <= len(vals) <= 20 and all(v == v.lower() and " " not in v for v in vals)


def test_unrequested_ids_are_not_built():
    assert defs(ids={"first_name"}).keys() == {"first_name"}
