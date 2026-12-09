"""Name rows for train_v3 (T2): lists, "Last, First", initials, suffixes, titles, in two labelling modes
(full = one person_name span; parts = first_name + last_name spans). Owner decision D2, 2026-12-09: parts are first and last only.
Run: .venv/bin/python -m pytest tests/test_name_rows.py -q"""
import random
import sys
from pathlib import Path

import pytest
from faker import Faker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train" / "dataset"))
from dataset_core import to_gliner  # noqa: E402
from name_rows import SHAPES, name_row  # noqa: E402

TITLES = ("Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Mx.")


def rows(mode, n=400, seed=1):
    rng, fake = random.Random(seed), Faker("en_US")
    fake.seed_instance(seed)
    return [name_row(rng, fake, mode) for _ in range(n)]


@pytest.mark.parametrize("mode", ["full", "parts"])
def test_spans_align_with_inference_tokens_and_never_overlap(mode):
    for text, spans, shape in rows(mode):
        assert spans, shape
        to_gliner(text, spans)          # raises on misalignment or overlap


def test_full_mode_uses_only_person_name_parts_mode_only_first_and_last():
    assert {l for _, sp, _ in rows("full") for _, _, l in sp} == {"person_name"}
    assert {l for _, sp, _ in rows("parts") for _, _, l in sp} == {"first_name", "last_name"}   # no middle name


def test_every_shape_is_produced():
    assert {s for _, _, s in rows("full", 800)} == set(SHAPES)


def test_commas_and_titles_stay_outside_spans():
    for mode in ("full", "parts"):
        for text, spans, _ in rows(mode):
            for s, e, _ in spans:
                v = text[s:e]
                assert not v.startswith(TITLES) and "," not in v and v == v.strip(), (mode, text, v)


def test_list_shape_tags_each_name_separately():
    for text, spans, shape in rows("full", 600):
        if shape == "list":
            names = [text[s:e] for s, e, _ in spans]
            assert len(names) >= 3 and len(set(names)) == len(names)
            assert all(", " + n not in names for n in names)       # a span never swallows the separator


def test_last_comma_first_labels_last_name_before_first_name():
    seen = False
    for text, spans, shape in rows("parts", 800):
        if shape == "last_first":
            (s1, e1, l1), (s2, e2, l2) = spans[:2]
            assert (l1, l2) == ("last_name", "first_name") and text[e1:s2] == ", "
            seen = True
    assert seen


def test_initials_and_suffixes_are_inside_the_name_span():
    seen_i = seen_s = False
    for text, spans, shape in rows("full", 800):
        if shape == "initial":
            assert any(len(text[s:e].split()[0]) == 2 and text[s:e].split()[0].endswith(".") for s, e, _ in spans)
            seen_i = True
        if shape == "suffix":
            assert any(text[s:e].endswith(("Jr.", "Sr.", "II", "III", "IV")) for s, e, _ in spans)
            seen_s = True
    assert seen_i and seen_s


def test_same_seed_same_rows_different_seed_different_rows():
    assert rows("full", 50, 3) == rows("full", 50, 3)
    assert rows("full", 50, 3) != rows("full", 50, 4)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        name_row(random.Random(0), Faker(), "middle")
