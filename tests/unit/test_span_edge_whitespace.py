"""Review round 2: a masked value must not swallow the space next to it ("Kevin Brown TX" -> "[PERSON 1][STATE 1]")."""
import sys
from pathlib import Path

from models.schemas import DetectedSpan  # noqa: E402
from pipeline.orchestrator import _trim_edge_whitespace  # noqa: E402


def span(text, start, end, eid="person_name"):
    return DetectedSpan(text=text, start=start, end=end, entity_id=eid, display_name="Person", confidence=0.9, source="ner")


def test_trailing_space_is_given_back():
    t = "Kevin Brown TX office"
    out = _trim_edge_whitespace([span("Kevin Brown ", 0, 12)])
    assert (out[0].start, out[0].end, out[0].text) == (0, 11, "Kevin Brown")
    assert t[out[0].start:out[0].end] == out[0].text


def test_leading_and_trailing_whitespace_both_trimmed():
    out = _trim_edge_whitespace([span("  Maria Lopez\t", 4, 18)])
    assert (out[0].start, out[0].end, out[0].text) == (6, 17, "Maria Lopez")


def test_clean_spans_are_returned_unchanged():
    s = span("Maria", 0, 5)
    assert _trim_edge_whitespace([s]) == [s]


def test_a_whitespace_only_span_is_dropped():
    assert _trim_edge_whitespace([span("   ", 3, 6)]) == []


def test_inner_whitespace_is_kept():
    out = _trim_edge_whitespace([span("Maria  Lopez ", 0, 13)])
    assert out[0].text == "Maria  Lopez" and out[0].end == 12
