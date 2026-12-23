"""Context groups (train/dataset/data/tagged_contexts.yaml): product-name negatives, coordinated names, directories, hard name formats.
Run: .venv/bin/python -m pytest tests/training/test_tagged_contexts.py -q"""
import random
import re
import sys
from pathlib import Path

import pytest
from faker import Faker

ROOT = Path(__file__).resolve().parents[2]
from dataset_core import to_gliner  # noqa: E402
import context_rows  # noqa: E402

TAGGED = ROOT / "train/dataset/data/tagged_contexts.yaml"
ENT = {"email_address": "ana.ruiz@example.com", "phone_number": "+1 415-555-0134", "employee_id": "EMP-48213"}


@pytest.fixture(scope="module")
def spec():
    return context_rows.load_tagged(TAGGED)


def rows(spec, group, n=600, seed=5):
    rng, fake = random.Random(seed), Faker("en_US")
    fake.seed_instance(seed)
    return [context_rows.tagged_row(spec, rng.choice(spec["groups"][group]["frames"]), rng, fake, ENT.get) for _ in range(n)]


def test_every_row_aligns_and_tags_exactly_the_value(spec):
    for g in spec["groups"]:
        for text, sp in rows(spec, g):
            to_gliner(text, sp)
            for s, e, _ in sp:
                assert text[s:e] == text[s:e].strip() and text[s:e]


def test_product_negatives_have_no_spans_and_contain_title_case_names(spec):
    rs = rows(spec, "product_negatives")
    assert all(not sp for _, sp in rs)
    assert any(re.search(r"Voice Agent|Admin Dashboard|[A-Z][a-z]+ (Dashboard|Portal|Builder)", t) for t, _ in rs)


def test_coordinated_names_are_separate_spans_joining_words_outside(spec):
    rs = rows(spec, "coordinated_names", 1500)
    for text, sp in rs:
        assert {l for _, _, l in sp} <= {"first_name", "last_name"}
        for s, e, _ in sp:
            v = text[s:e]
            assert not re.search(r"\b(and|or|cc|CC|Cc)\b|[,;&/]", v), (text, v)
    assert sum(1 for _, sp in rs if sum(l == "first_name" for *_, l in sp) >= 2) > 500


def test_directory_rows_tag_name_role_email_phone_employee_id(spec):
    labels = {l for t, sp in rows(spec, "directory", 800) for *_, l in sp}
    assert {"first_name", "last_name", "email_address", "phone_number", "employee_id", "occupation_title"} <= labels
    assert "state_id_number" not in labels
    joined = "\n".join(t for t, _ in rows(spec, "directory", 800))
    for sep in ("—", "–", " | ", "\t", ","):
        assert sep in joined


def test_hard_formats_cover_caps_lowercase_last_first_csv(spec):
    rs = rows(spec, "hard_formats", 1500)
    joined = "\n".join(t for t, _ in rs)
    assert re.search(r"\b[A-Z]{3,}, [A-Z]{3,}\b", joined)
    assert re.search(r"\bdr [a-z]+ [a-z]+ said", joined)
    assert re.search(r"\b[A-Z][a-z]+, [A-Z][a-z]+;", joined)
    assert "first_name,last_name" in joined
    caps = [(t, sp) for t, sp in rs if "SIGNED BY" in t]
    assert caps and all(t[s:e].isupper() for t, sp in caps for s, e, _ in sp)


def test_deterministic(spec):
    assert rows(spec, "directory", 40) == rows(spec, "directory", 40)


def test_bad_spec_is_loud(tmp_path, spec):
    p = tmp_path / "x.yaml"
    p.write_text("fields: {a: {label: null, from: 'list:nope'}}\nlists: {}\nrows: {}\ngroups: {g: {frames: ['{a}']}}\n")
    with pytest.raises(context_rows.FramesError):
        context_rows.load_tagged(p)
    p.write_text("fields: {first: {label: first_name, from: 'fake:first_name'}}\nlists: {}\nrows: {}\ngroups: {g: {frames: ['{zzz}']}}\n")
    with pytest.raises(context_rows.FramesError):
        context_rows.load_tagged(p)


def test_rejected_values_are_redrawn(spec):
    rng, fake = random.Random(1), Faker("en_US")
    bad = {"EMP-48213"}
    for _ in range(200):
        text, sp = context_rows.tagged_row(spec, "{emp} {first}", rng, fake, ENT.get, lambda v: v in bad) or ("", [])
    # the entity source is constant here, so every draw is rejected: the row is still produced (the guard sees it later), never an endless loop
    assert text
    calls = []
    context_rows.tagged_row(spec, "{emp}", rng, fake, ENT.get, lambda v: calls.append(v) or True)
    assert len(calls) == spec["max_redraws"] + 1
