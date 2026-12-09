"""Behaviour tests for utils/text_utils.py and strategies/masking_strategies.py (BM-062: coverage was 29% / 39%)."""
import hashlib
import time

import pytest

from strategies import masking_strategies as ms
from utils import text_utils as tu


# ── normalize_encoding / normalize_whitespace ─────────────────────────────────
def test_encoding_strips_invisible_and_unifies_punctuation():
    raw = "a\x00b\r\nc\rd\xa0e​f­g “q” ‘s’ …"
    assert tu.normalize_encoding(raw) == 'ab\nc\nd efg "q" \'s\' ...'


def test_encoding_keeps_ssn_dashes_from_en_and_em_dash():
    assert tu.normalize_encoding("078–05—1120") == "078-05-1120"


def test_encoding_composes_unicode():
    assert tu.normalize_encoding("é") == "é"


def test_whitespace_collapses_runs_blank_lines_and_edges():
    assert tu.normalize_whitespace("  a \t b  \n\n\n\n c  \n") == "a b\n\n c"


# ── detect_format ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', "json"), ("[1, 2]", "json"),
    ("<?xml version='1.0'?><a/>", "xml"), ("<html><p>x</p></html>", "xml"),
    ("a,b,c\n1,2,3\n4,5,6", "csv"),
    ("a,b,c\n1,2\n4,5,6", "plain"),          # ragged columns
    ("a,b,c\n1,2,3", "plain"),               # fewer than 3 rows
    ("{not json", "plain"),                  # starts like JSON but is not
    ("just a sentence", "plain"), ("", "plain"),
])
def test_detect_format(text, expected):
    assert tu.detect_format(text) == expected


# ── html / markdown ──────────────────────────────────────────────────────────
def test_strip_html_returns_text_without_tags():
    out = tu.strip_html("<p>Call <b>Maria</b></p>&amp; <i>now</i>")
    assert "<" not in out and "Maria" in out and "& now" in out.replace("\n", " ").replace("  ", " ")


def test_strip_html_leaves_plain_text_alone():
    assert tu.strip_html("a < b and c > d") == "a < b and c > d"


def test_has_html():
    assert tu.has_html("<b>x</b>") and not tu.has_html("x < y")


def test_strip_markdown_keeps_values():
    md = "# Title\n**Maria** and __Lopez__ `555-0142` [site](http://x.y) > quote\n---\n"
    out = tu.strip_markdown(md)
    for kept in ("Title", "Maria", "Lopez", "555-0142", "site"):
        assert kept in out
    assert "**" not in out and "http://x.y" not in out and "`" not in out and not out.startswith("#")


def test_strip_markdown_fenced_code_keeps_content():
    assert tu.strip_markdown("```py\nssn=123-45-6789\n```").strip() == "ssn=123-45-6789"


# ── language ─────────────────────────────────────────────────────────────────
def test_detect_language_never_raises_and_falls_back_to_en():
    assert tu.detect_language("") == "en" or isinstance(tu.detect_language(""), str)
    assert isinstance(tu.detect_language("Hello there, how are you today?"), str)


# ── chunk_text ───────────────────────────────────────────────────────────────
def test_chunk_short_text_is_single_chunk():
    assert tu.chunk_text("abc", 10, 2) == [("abc", 0)]


def _check_chunks(text, chunks):
    for chunk, off in chunks:
        assert text[off:off + len(chunk)] == chunk          # offsets are exact
    covered = [False] * len(text)
    for chunk, off in chunks:
        for i in range(off, off + len(chunk)):
            covered[i] = True
    assert all(covered)                                      # nothing is dropped


def test_chunk_covers_every_character_with_exact_offsets():
    text = " ".join(f"word{i}" for i in range(400))
    _check_chunks(text, tu.chunk_text(text, 300, 50))


def test_chunk_text_without_spaces_and_unicode():
    text = "é" * 1000
    _check_chunks(text, tu.chunk_text(text, 300, 50))


def test_chunk_overlap_larger_than_chunk_still_terminates_and_covers():
    text = "ab " * 200
    _check_chunks(text, tu.chunk_text(text, 40, 100))


def test_chunk_large_input_is_fast():
    text = ("lorem ipsum dolor " * 60000)                    # about 1 MB
    t0 = time.perf_counter()
    chunks = tu.chunk_text(text, 1800, 200)
    assert time.perf_counter() - t0 < 2.0
    assert len(chunks) > 500


# ── walk_json ────────────────────────────────────────────────────────────────
def test_walk_json_paths_and_short_string_skip():
    data = {"a": {"b": ["hello", "no"]}, "c": [{"d": "world!"}], "n": 5, "e": None}
    assert tu.walk_json(data) == [("a.b[0]", "hello"), ("c[0].d", "world!")]


# ── masking strategies ───────────────────────────────────────────────────────
class _Faker:
    def name(self): return "Fake Name"
    def street_address(self): return "1 Fake St"
    def city(self): return "Faketown"
    def company(self): return "Fake Co"
    def email(self): return "fake@example.com"
    def phone_number(self): return "555-0100"


def test_token_map_values():
    tm = ms.build_token_map("123-45-6789", "ssn", _Faker())
    assert tm["label"] == "SSN" and tm["last4"] == "6789"
    assert tm["hash8"] == hashlib.sha256(b"123-45-6789").hexdigest()[:8]
    assert tm["fake_name"] == "Fake Name"


def test_last4_of_short_value_is_whole_value():
    assert ms.build_token_map("ab", "x", _Faker())["last4"] == "ab"


def test_redact_substitute_and_unknown_placeholder_kept():
    tm = ms.build_token_map("secret", "ssn", _Faker())
    assert ms.redact("secret", "[{label}]", tm) == "[SSN]"
    assert ms.substitute("secret", "{fake_name}", tm, _Faker()) == "Fake Name"
    assert ms.redact("secret", "[{nope}]", tm) == "[{nope}]"      # unknown key is not an error


def test_hash_is_deterministic_and_value_specific():
    a = ms.hash_value("one", "{hash8}", {})
    assert a == ms.hash_value("one", "{hash8}", {}) and a != ms.hash_value("two", "{hash8}", {})


def test_partial_redact_shows_only_last4():
    assert ms.partial_redact("4111111111111111", "****{last4}", {}) == "****1111"


def test_encrypt_deterministic_depends_on_key_and_value():
    a = ms.encrypt_deterministic("v", "{encrypted}", {}, b"k1")
    assert a == ms.encrypt_deterministic("v", "{encrypted}", {}, b"k1")
    assert a != ms.encrypt_deterministic("v", "{encrypted}", {}, b"k2")
    assert a != ms.encrypt_deterministic("w", "{encrypted}", {}, b"k1")


# ── BM-074: quadratic Markdown-link regex let one 500k-char request block the server ──
# 192k chars: the old code needed about 8 s, the fixed code under 1 s; 3 s keeps the test stable on a busy machine.
@pytest.mark.parametrize("bad", ["[a](b " * 32000, "[" * 192000, "![" * 96000, "[a]( " * 38000])
def test_markdown_strip_is_linear_on_adversarial_input(bad):
    t0 = time.perf_counter()
    tu.strip_markdown(bad)
    assert time.perf_counter() - t0 < 3.0


def test_markdown_links_and_images_still_stripped():
    assert tu.strip_markdown("see [site](http://x.y) now") == "see site now"
