"""BM-198 (owner policy 16 Dec): the title "Dr." / "Doctor" is not part of the name, whichever layer found the span (regex or either GLiNER)."""
import asyncio

import pytest

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.orchestrator import compile_leading_words, _trim_leading_words
from tests.support import StubLayer, make_pipeline


def span(text, start, eid="person_name", source="ner"):
    return DetectedSpan(text=text, start=start, end=start + len(text), entity_id=eid, display_name=eid, confidence=0.99, source=source)


@pytest.fixture(scope="module")
def res():
    return compile_leading_words(AppConfig())


@pytest.mark.parametrize("text,kept,lead", [
    ("Dr. Peterson, Joy H", "Peterson, Joy H", 4),
    ("Dr Anna Kowalski", "Anna Kowalski", 3),
    ("Doctor Miguel Santos", "Miguel Santos", 7),
    ("dr. lee", "lee", 4),
    ("Dr.  Robert Hayes", "Robert Hayes", 5),
])
def test_title_is_cut_from_the_front(res, text, kept, lead):
    out = _trim_leading_words([span(text, 10)], res)[0]
    assert (out.text, out.start, out.end) == (kept, 10 + lead, 10 + lead + len(kept))


@pytest.mark.parametrize("text", ["Drake Peterson", "Drew Lee", "Doctorow", "Dr.", "Dr. ", "Peterson"])
def test_names_that_only_look_like_a_title_are_untouched(res, text):
    s = span(text, 0)
    assert _trim_leading_words([s], res) == [s]


def test_only_flagged_entities_are_trimmed(res):
    s = span("Dr. Smith Street", 0, eid="street_address")
    assert _trim_leading_words([s], res) == [s]


def test_physician_and_card_holder_are_flagged_too(res):
    for eid in ("physician_name", "card_holder_name"):
        assert _trim_leading_words([span("Dr. Peterson", 0, eid=eid)], res)[0].text == "Peterson"


class OneSpanLayer(StubLayer):
    def __init__(self, s):
        super().__init__()
        self.s = s

    async def analyze(self, *a):
        return [self.s]


def test_end_to_end_model_span_with_title_leaves_dr_visible_and_masks_the_name():
    text = "WellStar Hospital Dr. Peterson, Joy H Last active"
    start = text.index("Dr.")
    p = make_pipeline(StubLayer(), OneSpanLayer(span("Dr. Peterson, Joy H", start)))
    out = asyncio.run(p.process(text))
    assert "Dr. {PERSON:1}" in out.masked_text and "Peterson" not in out.masked_text
