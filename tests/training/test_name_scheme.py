"""One name scheme. earlier datasets taught the same kind of name two ways (a merged `person_name` span in some rows, separate
`first_name` / `last_name` spans in others), so the model sometimes labelled the halves of one name differently (18 cases in 3,840 test rows).
first_name + last_name only; `person_name` leaves the training data (it stays an API alias, not a model label)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train" / "dataset"))
from name_scheme import apply_name_scheme  # noqa: E402

CFG = {"retire": ["person_name"], "prefix_tokens": ["S/o", "W/o", "D/o", "Mr.", "Dr."], "suffix_tokens": ["Esq.", "PhD", "MD"],
       "attach_suffix_tokens": ["Jr.", "Sr.", "II", "III"], "single_token_label": "first_name"}


def row(text, value, eid="person_name"):
    s = text.index(value)
    return {"text": text, "spans": [(s, s + len(value), eid)]}


def tagged(r):
    return [(r["text"][s:e], i) for s, e, i in r["spans"]]


@pytest.mark.parametrize("value,expected", [
    ("Nicole Walters", [("Nicole", "first_name"), ("Walters", "last_name")]),
    ("Christopher K. Henry", [("Christopher K.", "first_name"), ("Henry", "last_name")]),
    ("Tracey Phelps Esq.", [("Tracey", "first_name"), ("Phelps", "last_name")]),
    ("W/o Brenda Gonzalez", [("Brenda", "first_name"), ("Gonzalez", "last_name")]),
    ("John Smith Jr.", [("John", "first_name"), ("Smith Jr.", "last_name")]),
    ("Natalie", [("Natalie", "first_name")]),
    ("Choi Hyun Woo", [("Choi Hyun", "first_name"), ("Woo", "last_name")]),     # documented limit: Korean order is ambiguous, last token is the last name
])
def test_a_full_name_becomes_first_and_last(value, expected):
    r = apply_name_scheme([row(f"Contact {value} today.", value)], CFG)[0]
    assert tagged(r) == expected


def test_other_labels_and_text_are_untouched():
    r = {"text": "Dr. Jane Roe, card 4111", "spans": [(4, 12, "physician_name"), (19, 23, "card_last4")]}
    assert apply_name_scheme([r], CFG)[0] == r


def test_a_span_that_is_only_a_prefix_or_suffix_is_dropped_not_mislabelled():
    r = apply_name_scheme([row("Signed by Esq. today", "Esq.")], CFG)[0]
    assert r["spans"] == []


def test_no_span_overlaps_and_all_stay_inside_the_text():
    r = apply_name_scheme([row("Contact Mark Will Murphy today.", "Mark Will Murphy")], CFG)[0]
    spans = sorted(r["spans"])
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])) and all(0 <= s < e <= len(r["text"]) for s, e, _ in spans)


def test_a_disabled_scheme_changes_nothing():
    r = row("Contact Nicole Walters today.", "Nicole Walters")
    assert apply_name_scheme([r], None)[0] == r


AMBIG = {**CFG, "drop_ambiguous_three_token_names": True}


@pytest.mark.parametrize("value", ["Kim Min Soo", "Ana Sofia Nogueira", "Mark Will Murphy"])
def test_a_three_word_name_is_dropped_when_its_split_is_ambiguous(value):
    assert apply_name_scheme([row(f"Contact {value} today.", value)], AMBIG) == []


@pytest.mark.parametrize("value,expected", [
    ("James Mitchell III", [("James", "first_name"), ("Mitchell III", "last_name")]),
    ("Tracey Phelps Esq.", [("Tracey", "first_name"), ("Phelps", "last_name")]),
    ("Christopher K. Henry", [("Christopher K.", "first_name"), ("Henry", "last_name")]),     # a middle initial is not ambiguous
])
def test_suffix_and_initial_names_are_kept_when_ambiguity_dropping_is_on(value, expected):
    out = apply_name_scheme([row(f"Contact {value} today.", value)], AMBIG)
    assert len(out) == 1 and tagged(out[0]) == expected


def test_a_share_of_full_names_stays_whole_as_person_name():
    """keep_whole_fraction: that share of rows (chosen by row id, so the build is reproducible) keeps the full name as ONE person_name
    span; the rest are split. The model then learns both labels; the service asks for one or the other per request."""
    rows = [{"id": f"r{i}", "text": "Contact Olivia Martin today.", "spans": [(8, 21, "person_name")]} for i in range(400)]
    out = apply_name_scheme(rows, {**CFG, "keep_whole_fraction": 0.5})
    whole = [r for r in out if r["spans"] == [(8, 21, "person_name")]]
    split = [r for r in out if r["spans"] == [(8, 14, "first_name"), (15, 21, "last_name")]]
    assert len(whole) + len(split) == 400 and 150 < len(whole) < 250
    assert apply_name_scheme(rows, {**CFG, "keep_whole_fraction": 0.5}) == out          # same rows every build


def test_in_whole_rows_every_name_is_person_name_joined_when_adjacent_and_also_when_alone():
    rows = [{"id": f"p{i}", "text": "Dear Olivia Martin, and Ann.", "spans": [(5, 11, "first_name"), (12, 18, "last_name"), (24, 27, "first_name")]}
            for i in range(400)]
    out = apply_name_scheme(rows, {**CFG, "keep_whole_fraction": 0.5})
    whole = [r for r in out if r["spans"] == [(5, 18, "person_name"), (24, 27, "person_name")]]
    assert 150 < len(whole) < 250 and all(r["spans"] == rows[0]["spans"] for r in out if r not in whole)
