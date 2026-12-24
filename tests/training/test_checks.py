"""train/checks.py: rows are cleaned like production, labels sit on whole words, negatives never contradict a label, test data stays out."""
import random

import pytest

from checks import Guard, SpanAlignmentError, clean_row, load_tests, pick_negatives, to_gliner


def test_labels_are_placed_on_the_words_the_model_sees():
    text = "Contact John Smith, SSN 123-45-6789."
    g = to_gliner(text, [(8, 18, "name"), (24, 35, "ssn")])
    assert g["tokenized_text"] == ["Contact", "John", "Smith", ",", "SSN", "123-45-6789", "."]
    assert g["ner"] == [[1, 2, "name"], [5, 5, "ssn"]]


@pytest.mark.parametrize("text, spans", [("ID ABC123456", [(6, 12, "x")]), ("John Smith here", [(0, 10, "a"), (5, 10, "b")])])
def test_a_label_inside_a_word_or_over_another_label_is_refused(text, spans):
    with pytest.raises(SpanAlignmentError):
        to_gliner(text, spans)


def test_cleaning_moves_the_labels_with_the_text():
    t = "Call   Jane O’Brien  on   555-0100 today"
    s, p = t.index("Jane"), t.index("555")
    text, spans = clean_row(t, [(s, s + 12, "n"), (p, p + 8, "p")])
    assert text == "Call Jane O'Brien on 555-0100 today"
    assert [text[a:b] for a, b, _ in spans] == ["Jane O'Brien", "555-0100"]


def test_a_value_that_cleaning_would_change_is_refused():
    t = "Owner Jane  Roe signed"
    assert clean_row(t, [(6, 15, "n")]) is None


def test_negatives_never_contradict_a_label_of_the_row():
    labels, same = ["full name", "first name", "last name", "email", "city", "ssn"], [["full name", "first name", "last name"]]
    for seed in range(100):
        neg = pick_negatives(["first name", "email"], labels, same, random.Random(seed), 6, 25)
        assert set(neg) <= {"city", "ssn"} and len(neg) == len(set(neg)) <= 2
        assert 1 <= len(pick_negatives([], labels, same, random.Random(seed), 3, 25)) <= 3      # a row without private data still teaches something
        assert pick_negatives(["email", "city"], labels, same, random.Random(seed), 6, 2) == []    # the model takes at most max_total labels


def test_a_fully_labelled_row_is_asked_as_many_kinds_as_the_model_takes():
    labels, same = [f"kind {n}" for n in range(141)], [["kind 1", "kind 2"]]
    neg = pick_negatives(["kind 1", "kind 7"], labels, same, random.Random(1), 6, 25, fill=True)
    assert len(neg) == len(set(neg)) == 23 and not {"kind 1", "kind 2", "kind 7"} & set(neg)
    assert len(pick_negatives([], labels, same, random.Random(1), 6, 25, fill=True)) == 25
    asked = {n for seed in range(60) for n in pick_negatives(["kind 1"], labels, same, random.Random(seed), 6, 25, fill=True)}
    assert len(asked) == 139                                    # over many rows every other kind comes up


def test_guard_refuses_test_text_and_test_values_but_not_other_rows():
    text = "The quick brown fox jumps over the lazy dog near the river bank today."
    g = Guard([("T1", text, ["4111111111111111", "12345"])], ngram=6, max_shared=2, min_value_chars=8, value_max_test_rows=3)
    assert g.reason(text, []) and g.reason("Card is 4111111111111111 ok", ["4111111111111111"])
    assert g.reason("A completely different sentence about shipping.", []) is None and g.reason("code 12345 here", ["12345"]) is None


def test_a_missing_test_set_stops_the_build(monkeypatch):
    monkeypatch.delenv("MASKER_EVAL_DIR", raising=False)
    with pytest.raises(SystemExit, match="environment variable"):
        load_tests(["${MASKER_EVAL_DIR}/x.jsonl"])
    with pytest.raises(SystemExit, match="not found"):
        load_tests(["tests/fixtures/no_such_file.jsonl"])
    assert len(load_tests(["tests/fixtures/validation_dataset.csv"])) == 100
