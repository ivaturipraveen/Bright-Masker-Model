"""Unit tests for builder.core (BM-024 tokenization, BM-027 contamination guard). Run:
   Bright-Masker-Model/.venv/bin/python -m pytest tests/test_dataset_core.py -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train" / "dataset"))
from dataset_core import Guard, SpanAlignmentError, render, to_gliner, tokenize  # noqa: E402


def decode(rec, i, j):
    return " ".join(rec["tokenized_text"][i:j + 1])


def test_tokens_match_inference_splitter_not_whitespace():
    words = [w for w, _, _ in tokenize("Contact John Smith, SSN 123-45-6789.")]
    assert words == ["Contact", "John", "Smith", ",", "SSN", "123-45-6789", "."]   # whitespace split() would give "Smith," and "123-45-6789."


def test_span_before_punctuation_is_aligned():
    text = "Contact John Smith, SSN 123-45-6789."
    rec = to_gliner(text, [(8, 18, "person full name"), (24, 35, "ssn label")])
    (a, b, l1), (c, d, l2) = rec["ner"]
    assert (decode(rec, a, b), l1) == ("John Smith", "person full name")
    assert (decode(rec, c, d), l2) == ("123-45-6789", "ssn label")


def test_email_span_covers_all_its_tokens():
    text = "Mail a.b@x.com now"
    rec = to_gliner(text, [(5, 14, "email")])
    i, j, _ = rec["ner"][0]
    assert j - i + 1 == len([w for w, _, _ in tokenize("a.b@x.com")])


def test_span_inside_a_token_is_rejected_not_guessed():
    with pytest.raises(SpanAlignmentError):
        to_gliner("ID ABC123456", [(6, 12, "x")])        # starts mid-token


def test_overlapping_spans_rejected():
    with pytest.raises(SpanAlignmentError):
        to_gliner("John Smith here", [(0, 10, "a"), (5, 10, "b")])


def test_render_offsets_are_exact_and_escapes_work():
    text, spans = render("{{ref}} Name: {value}, id {other}!", value=("Ann Lee", "person"), other=("X-1", "id"))
    assert text == "{ref} Name: Ann Lee, id X-1!"
    assert [(text[s:e], lbl) for s, e, lbl in spans] == [("Ann Lee", "person"), ("X-1", "id")]


def test_render_untagged_filler_has_no_span():
    text, spans = render("Phone: {value}", value=("not provided", None))
    assert text == "Phone: not provided" and spans == []


def test_guard_flags_ngram_overlap_and_long_values_but_not_clean_rows():
    tests = [("T1", "The quick brown fox jumps over the lazy dog near the river bank today.", ["4111111111111111"])]
    g = Guard(tests, ngram=6, max_shared=2, min_value_chars=8)
    assert g.reason("The quick brown fox jumps over the lazy dog near the river bank today.", [])
    assert g.reason("Card is 4111111111111111 ok", ["4111111111111111"])
    assert g.reason("A completely different sentence about shipping schedules.", []) is None


def test_guard_ignores_short_values():
    g = Guard([("T1", "see you at 12345 tomorrow", ["12345"])], ngram=6, max_shared=2, min_value_chars=8)
    assert g.reason("code 12345 here", ["12345"]) is None
