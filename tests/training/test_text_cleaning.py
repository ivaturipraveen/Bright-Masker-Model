"""the training text must be cleaned by the same steps production applies before the model sees it (masker/text.py),
with every span moved to its new offsets. A row whose span value does not survive cleaning intact is rejected, never kept mislabelled."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train" / "dataset"))
from text_cleaning import clean_row  # noqa: E402


def vals(text, spans):
    return [(text[s:e], i) for s, e, i in spans]


def test_double_spaces_collapse_and_spans_follow():
    t = "Call   Jane Roe  on   555-0100 today"
    s = t.index("Jane Roe"); p = t.index("555-0100")
    out = clean_row(t, [(s, s + 8, "n"), (p, p + 8, "p")])
    assert out[0] == "Call Jane Roe on 555-0100 today"
    assert vals(*out) == [("Jane Roe", "n"), ("555-0100", "p")]


def test_encoding_artifacts_are_normalised_like_production():
    t = "Name: O’Brien\r\nSSN 078-05-1120"
    s = t.index("O’Brien"); p = t.index("078")
    out = clean_row(t, [(s, s + 7, "n"), (p, p + 11, "ssn")])
    assert out[0] == "Name: O'Brien\nSSN 078-05-1120"
    assert vals(*out) == [("O'Brien", "n"), ("078-05-1120", "ssn")]


def test_leading_and_trailing_whitespace_is_stripped():
    t = "  \n Email a@b.co  "
    s = t.index("a@b.co")
    out = clean_row(t, [(s, s + 6, "e")])
    assert out[0] == "Email a@b.co" and vals(*out) == [("a@b.co", "e")]


def test_a_value_that_contains_a_double_space_is_rejected_not_changed():
    t = "Owner Jane  Roe signed"
    s = t.index("Jane  Roe")
    assert clean_row(t, [(s, s + 9, "n")]) is None


def test_clean_text_is_returned_unchanged():
    t = "Plain text with Jane Roe."
    s = t.index("Jane Roe")
    assert clean_row(t, [(s, s + 8, "n")]) == (t, [(s, s + 8, "n")])


def test_template_key_ignores_names_but_keeps_value_formats():
    from build_dataset import _skeleton
    a = _skeleton("Contact Jane Roe now", [(8, 16, "p")])
    b = _skeleton("Contact Omar Khan now", [(8, 17, "p")])
    d1 = _skeleton("Due 12/05/2024 ok", [(4, 14, "d")])
    d2 = _skeleton("Due 2024-05-12 ok", [(4, 14, "d")])
    assert a == b and d1 != d2
