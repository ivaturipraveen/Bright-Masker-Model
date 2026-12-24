"""Values returned to the caller must be the caller's own text (before clean-up), so a caller that searches its message for them finds them."""
from utils.text_utils import normalize_encoding, normalize_whitespace, original_value

RAW = ("Daniel Carter \u2014 Project Manager \u2014 daniel.carter@example.com \u2014 415-555-0101\n"
       "Robert\u00a0Williams \u2014 robert.williams@example.com \u2014 EMP-203 and \u201cO\u2019Brien\u201d  Lee")
CLEAN = normalize_whitespace(normalize_encoding(RAW))

def _span(value, nth=0):
    i = -1
    for _ in range(nth + 1):
        i = CLEAN.index(value, i + 1)
    return i, i + len(value)

def test_dash_value_maps_back_to_the_raw_text():
    s, e = _span("Daniel Carter - Project")
    v = original_value(RAW, CLEAN, s, e)
    assert v == "Daniel Carter \u2014 Project" and v in RAW

def test_value_with_trailing_dash_maps_back():
    s, e = _span("robert.williams@example.com -")
    assert original_value(RAW, CLEAN, s, e) == "robert.williams@example.com \u2014"

def test_nbsp_curly_quotes_and_double_space_map_back():
    for v in ("Robert Williams", "O'Brien\" Lee"):
        s, e = _span(v)
        out = original_value(RAW, CLEAN, s, e)
        assert out in RAW and normalize_whitespace(normalize_encoding(out)) == v

def test_unchanged_text_is_returned_as_is_and_repeats_keep_their_order():
    raw = "Ann met Ann."; s, e = 8, 11
    assert original_value(raw, raw, s, e) == "Ann"

def test_unmappable_value_falls_back_to_the_cleaned_value():
    assert original_value("**Ann** Lee", "Ann Lee", 0, 7) == "Ann Lee"


def test_api_response_returns_raw_values():
    from app import _build_mask_response
    from config import AppConfig
    from models.schemas import DetectedSpan, PipelineOutput, ProcessingStats
    s, e = _span("Daniel Carter - Project")
    span = DetectedSpan(entity_id="person_name", display_name="Person", text=CLEAN[s:e], start=s, end=e, confidence=0.85, source="pattern")
    out = PipelineOutput(original_text=RAW, cleaned_text=CLEAN, masked_text=CLEAN, detected_spans=[span], masked_spans=[],
                         stats=ProcessingStats(total_ms=0, pattern_ms=0, ner_ms=0, spans_pattern=1, spans_ner=0, spans_total=1, language="en"))
    resp = _build_mask_response(out, AppConfig(), 1.0)
    assert resp.spans[0].original == "Daniel Carter \u2014 Project" and resp.spans[0].original in RAW


def test_positions_point_at_the_value_in_the_raw_text():
    from utils.text_utils import original_span
    for v, nth in (("Daniel Carter - Project", 0), ("robert.williams@example.com -", 0), ("Robert Williams", 0), ("O'Brien\" Lee", 0)):
        s, e = _span(v, nth)
        a, b = original_span(RAW, CLEAN, s, e)
        assert RAW[a:b] == original_value(RAW, CLEAN, s, e)


def test_positions_of_a_repeated_value_follow_the_occurrence():
    from utils.text_utils import original_span
    raw = "Ann  met Ann."                       # the double space is cleaned away, so offsets differ
    clean = normalize_whitespace(raw)
    assert original_span(raw, clean, clean.rindex("Ann"), clean.rindex("Ann") + 3) == (9, 12)


def test_unmappable_value_has_no_position():
    from utils.text_utils import original_span
    assert original_span("**Ann** Lee", "Ann Lee", 0, 7) is None


def test_api_spans_carry_start_and_end_on_the_callers_text():
    from app import _build_mask_response
    from config import AppConfig
    from models.schemas import DetectedSpan, PipelineOutput, ProcessingStats
    spans = []
    for v in ("Daniel Carter - Project", "robert.williams@example.com"):
        s, e = _span(v)
        spans.append(DetectedSpan(entity_id="person_name", display_name="Person", text=v, start=s, end=e, confidence=0.9, source="ner"))
    out = PipelineOutput(original_text=RAW, cleaned_text=CLEAN, masked_text=CLEAN, detected_spans=spans, masked_spans=[],
                         stats=ProcessingStats(total_ms=0, pattern_ms=0, ner_ms=0, spans_pattern=0, spans_ner=2, spans_total=2, language="en"))
    for sp in _build_mask_response(out, AppConfig(), 1.0).spans:
        assert RAW[sp.start:sp.end] == sp.original
