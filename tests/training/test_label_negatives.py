"""GLiNER draws 'negative' label types from other rows in the batch. If a negative is another spelling of the row's own positive label
(first_name vs 'first name') the model is told the same value both is and is not that entity. Rows now carry explicit, conflict-free negatives."""
import random
import sys
from pathlib import Path

from dataset_core import conflict_groups, pick_negatives  # noqa: E402

POOL = ["first_name", "first name", "last_name", "last name", "person full name", "phone number", "phone_number", "email", "city", "ssn"]


def test_groups_join_spellings_of_one_label_and_configured_hierarchies():
    g = conflict_groups(POOL, extra=[["person full name", "first name", "last name"]])
    assert g["first_name"] == g["first name"] == g["person full name"] == g["last_name"]      # extra group links name parts to the full name
    assert g["phone number"] == g["phone_number"] and g["email"] != g["phone number"]


def test_negatives_never_conflict_with_any_positive_label_of_the_row():
    g = conflict_groups(POOL, extra=[["person full name", "first name", "last name"]])
    rng = random.Random(1)
    for _ in range(200):
        pos = ["first_name", "phone number"]
        negs = pick_negatives(pos, POOL, g, rng, max_k=5)
        assert not set(negs) & set(pos) and all(g[n] not in {g[p] for p in pos} for n in negs)
        assert len(negs) == len(set(negs)) <= 5


def test_rows_without_pii_get_real_negatives_so_they_are_not_trained_against_an_empty_label_list():
    """with no positives GLiNER builds an empty type list and swaps in a blank marker, so a no-PII row would teach nothing about
    the labels a user sends. It must carry the keyword's own label (the hint) plus others."""
    g = conflict_groups(POOL)
    rng = random.Random(2)
    for _ in range(100):
        negs = pick_negatives([], POOL, g, rng, max_k=5, hints=["ssn"])
        assert "ssn" in negs and 1 <= len(negs) <= 5 and len(negs) == len(set(negs))
        assert 1 <= len(pick_negatives([], POOL, g, rng, max_k=5)) <= 5


def test_negative_count_follows_positive_count():
    g = conflict_groups(POOL)
    rng = random.Random(2)
    sizes = {len(pick_negatives(["email"], POOL, g, rng, max_k=5)) for _ in range(100)}
    assert sizes == {0, 1}                                           # ratio 0..1 per positive, as the library default


def test_deterministic_for_a_seed():
    g = conflict_groups(POOL)
    a = [pick_negatives(["email", "city"], POOL, g, random.Random(3), 5) for _ in range(3)]
    assert a[0] == a[1] == a[2]


# the legacy generators sometimes put the keyword inside the tagged value ("DEA No: LL7400131"); the convention is tag the value only
from dataset_core import strip_keyword_prefix  # noqa: E402

PAT, KEEP = r"^[A-Za-z][A-Za-z ]{1,25}:\s+", r"(?i)^(lat|geo|coord)"


def test_keyword_colon_prefix_is_moved_out_of_the_tagged_span():
    t = "see DEA No: LL7400131 here"
    s, e = 4, 21
    assert strip_keyword_prefix(t, s, e, PAT, KEEP) == (12, 21)
    assert t[12:21] == "LL7400131"


def test_values_without_a_keyword_prefix_or_exempt_ones_are_unchanged():
    for v in ("LL7400131", "VIN#T5559DWVTBW9G3PHZ", "https://example.com/a", "geo:57.29,-72.6", "Latitude: 82.7, Longitude: 25.5", "12:30 PM", "Dr. Ann Lee"):
        t = f"x {v} y"
        assert strip_keyword_prefix(t, 2, 2 + len(v), PAT, KEEP) == (2, 2 + len(v)), v


def test_a_value_that_is_only_a_keyword_is_never_emptied():
    t = "x Name: y"
    assert strip_keyword_prefix(t, 2, 8, PAT, KEEP) == (2, 8)         # nothing would remain after the colon


def test_max_total_caps_positives_plus_negatives():
    """The trainer slices positives + negatives to label_sampling.max_types after shuffling; never hand it more than that."""
    g = conflict_groups(POOL)
    rng = random.Random(4)
    for _ in range(100):
        pos = ["email", "city", "ssn"]
        negs = pick_negatives(pos, POOL, g, rng, max_k=6, max_total=5)
        assert len(set(pos)) + len(negs) <= 5
        assert len(negs) == len(set(negs))
    assert pick_negatives(["email", "city", "ssn"], POOL, g, rng, max_k=6, max_total=3) == []
    for _ in range(100):
        negs = pick_negatives([], POOL, g, rng, max_k=6, hints=["ssn"], max_total=3)
        assert "ssn" in negs and 1 <= len(negs) <= 3
