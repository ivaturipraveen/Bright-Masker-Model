"""The proposed design end to end (MASK_DESIGN=proposed), with stub detector layers and the real merger, masking and self-check."""
import asyncio

import pytest

from config import AppConfig, Config
from exceptions import LayerFailureError
from models.schemas import DetectedSpan
from pipeline.pattern_layer import PatternLayer
from pipeline.proposed_merger import propagate_repeats
from tests.support import StubLayer, make_pipeline


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("MASK_DESIGN", "proposed")
    return AppConfig(settings=Config(model_profile="nvidia"))


def span(text, value, eid, source="ner", conf=0.9):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=eid, display_name=eid, confidence=conf,
                        source=source, detector="gliner" if source == "ner" else "regex", match_length=len(value))


class Layer(StubLayer):
    """Returns fixed spans; records how it was called. The name-list rescan belongs to the current design only."""

    def __init__(self, spans=(), rescored=()):
        super().__init__()
        self.spans, self.rescored, self.calls, self.regions = list(spans), list(rescored), [], []

    async def analyze(self, *a, **kw):
        self.calls.append((a, kw))
        return [x for x in self.spans if a[0][x.start:x.end] == x.text]       # a value that is no longer in the text is not found

    async def rescan_name_lists(self, *a, **kw):
        raise AssertionError("the proposed design does not rescan name lists")

    async def rescore(self, text, regions, entity_ids=None):
        self.regions.extend(text[a:b] for a, b, _ in regions)
        return list(self.rescored)


def run(pipe, text, **kw):
    return asyncio.run(pipe.process(text, **kw))


def real_regex_layer(cfg):
    PatternLayer._build_analyzer = lambda self: None
    return PatternLayer(cfg)


def test_only_bucket_a_regex_runs_and_presidio_is_off(cfg):
    pat = Layer()
    run(make_pipeline(pat, Layer(), cfg), "hello")
    (args, kw) = pat.calls[0]
    assert set(args[2]) == cfg.proof_ids and kw.get("use_presidio") is False


def test_selection_narrows_bucket_a(cfg):
    pat = Layer()
    run(make_pipeline(pat, Layer(), cfg), "hello", entity_ids=["email_address", "person_name"])
    assert set(pat.calls[0][0][2]) == {"email_address"}


def test_a_model_name_without_dr_is_masked(cfg):
    text = "Seen by Sarah Mitchell today"
    out = run(make_pipeline(Layer(), Layer([span(text, "Sarah Mitchell", "physician_name")]), cfg), text)
    assert "Sarah Mitchell" not in out.masked_text


def test_leftover_words_are_rescored_not_masked_blindly(cfg):
    text = "user at 10.0.0.14, zip 94612"
    ner = Layer([span(text, "10.0.0.14, zip", "ip_address")], rescored=[span(text, "94612", "zipcode")])
    out = run(make_pipeline(Layer([span(text, "10.0.0.14", "ip_address", "pattern", 1.0)]), ner, cfg), text)
    assert ner.regions == ["zip"]
    assert ", zip" in out.masked_text and "10.0.0.14" not in out.masked_text and "94612" not in out.masked_text


def test_a_second_mention_of_a_found_value_is_masked_too(cfg):
    text = "Sarah Mitchell called. Later Sarah Mitchell wrote."
    out = run(make_pipeline(Layer(), Layer([span(text, "Sarah Mitchell", "person_name")]), cfg), text)
    assert "Sarah Mitchell" not in out.masked_text


def test_repeats_are_whole_words_only():
    text = "Ana met Banana Ana"
    s = DetectedSpan(text="Ana", start=0, end=3, entity_id="person_name", display_name="p", confidence=0.9, source="ner")
    assert [(x.start, x.end) for x in propagate_repeats(text, [s], 3)] == [(0, 3), (15, 18)]


def test_self_check_fails_the_request_when_a_proven_value_is_left(cfg):
    class LosesCards(PatternLayer):
        calls = 0

        async def analyze(self, text, language, entity_ids=None, use_presidio=True):
            LosesCards.calls += 1
            spans = await super().analyze(text, language, entity_ids, use_presidio)
            return [] if LosesCards.calls == 1 else spans        # the first pass "misses" the card; the self-check pass does not
    LosesCards._build_analyzer = lambda self: None
    text = "Card 4111 1111 1111 1111 on file"
    with pytest.raises(LayerFailureError):
        run(make_pipeline(LosesCards(cfg), Layer(), cfg), text)


def test_self_check_passes_on_a_normal_request(cfg):
    text = "Card 4111 1111 1111 1111 for ana@example.com"
    out = run(make_pipeline(real_regex_layer(cfg), Layer(), cfg), text)
    assert "4111" not in out.masked_text and "ana@example.com" not in out.masked_text


def test_the_current_design_is_unchanged_by_default(monkeypatch):
    monkeypatch.delenv("MASK_DESIGN", raising=False)
    pat = Layer()
    run(make_pipeline(pat, StubLayer(), AppConfig(settings=Config(model_profile="nvidia"))), "hello")
    assert "use_presidio" not in pat.calls[0][1]


@pytest.mark.parametrize("text,value,eid", [
    ("API Key: f4e7b28c-1a9b-4f3d-982c-3a6b8e1d5c9a\n\nDeductions\n\nBusiness Expenses", "f4e7b28c-1a9b-4f3d-982c-3a6b8e1d5c9a", "cookie_session_token"),
    ("Use the API key P8sK2xzLmQ9rV4tY7bWnX3eCqRvFj1aU. Additionally, read the guide.", "P8sK2xzLmQ9rV4tY7bWnX3eCqRvFj1aU", "cookie_session_token"),
])
def test_self_check_does_not_join_a_keyword_to_the_word_after_a_masked_value(cfg, text, value, eid):
    r = run(make_pipeline(real_regex_layer(cfg), Layer([span(text, value, eid)]), cfg), text)
    assert value not in r.masked_text


@pytest.mark.parametrize("left", ["csrf_token=abcd1234", "API Key: f4e7b28c-1a9b-4f3d-982c-3a6b8e1d5c9a", "card 4111 1111 1111 1111"])
def test_self_check_still_sees_a_value_right_before_or_after_a_masked_one(cfg, left):
    """The value touches a masked range: it must fail the request, whatever fills the gap."""
    text = f"Ann {left}Ann"
    pipe = make_pipeline(real_regex_layer(cfg), Layer(), cfg)
    names = [span(text, "Ann", "first_name"), DetectedSpan(text="Ann", start=len(text) - 3, end=len(text), entity_id="first_name",
                                                           display_name="First Name", confidence=0.9, source="ner", match_length=3)]
    asyncio.run(pipe._ensure_initialized())
    proof = {e.id for e in cfg.entities_by_id.values() if e.proof}
    with pytest.raises(LayerFailureError):
        asyncio.run(pipe._self_check(text, "en", names, names, proof))


def test_self_check_ignores_the_masking_style(cfg):
    """A substitute (fake value) style may write a valid-looking card; only what is left of the caller's text is checked."""
    text = "Card 4111 1111 1111 1111 on file"
    pipe = make_pipeline(real_regex_layer(cfg), Layer(), cfg)
    pipe.masking_engine._apply_strategy = lambda *a, **k: "5555 5555 5555 4444"
    assert "4111" not in run(pipe, text).masked_text


def test_self_check_fails_when_a_span_is_not_masked(cfg):
    text = "Seen by Sarah Mitchell today"
    pipe = make_pipeline(Layer(), Layer([span(text, "Sarah Mitchell", "person_name")]), cfg)
    real = pipe.masking_engine.mask
    pipe.masking_engine.mask = lambda t, s: (real(t, s)[0], [])
    with pytest.raises(LayerFailureError):
        run(pipe, text)


PHONE = "Call her on 510-555-0148 today"


def test_a_model_imei_that_fails_the_check_is_asked_again_and_masked_as_the_next_best_label(cfg):
    ner = Layer([span(PHONE, "510-555-0148", "imei", conf=1.0)],
                rescored=[span(PHONE, "510-555-0148", "imei", conf=1.0), span(PHONE, "510-555-0148", "phone_number", conf=0.97)])
    out = run(make_pipeline(Layer(), ner, cfg), PHONE)
    assert ner.regions == ["510-555-0148"]
    assert [(s.original, s.entity_id) for s in out.masked_spans] == [("510-555-0148", "phone_number")]


def test_a_value_whose_label_fails_and_gets_no_other_label_is_still_masked(cfg):
    ner = Layer([span(PHONE, "510-555-0148", "imei", conf=1.0)], rescored=[])
    out = run(make_pipeline(Layer(), ner, cfg), PHONE)
    assert "510-555-0148" not in out.masked_text
    assert [s.entity_id for s in out.masked_spans] == [cfg.global_config.failed_check_fallback_entity]


def test_overlapping_values_that_fail_their_checks_become_one_masked_value(cfg):
    text = "Ref 510-555-0148-77 end"
    ner = Layer([span(text, "510-555-0148", "imei", conf=1.0), span(text, "555-0148-77", "iban", conf=0.9)], rescored=[])
    out = run(make_pipeline(Layer(), ner, cfg), text)
    assert [(s.original, s.entity_id) for s in out.masked_spans] == [("510-555-0148-77", cfg.global_config.failed_check_fallback_entity)]


def test_masking_is_done_on_the_original_text(cfg):
    """Everything outside the found values comes back exactly as sent, and the spans give positions in the caller's text."""
    raw = "\u201cHi\u201d\u2014 **note**\r\n\tSarah  Mitchell  & <i>co</i> \u2026 "
    ner = Layer([span('"Hi"- note\n Sarah Mitchell & <i>co</i> ...', "Sarah Mitchell", "person_name")])
    out = run(make_pipeline(Layer(), ner, cfg), raw)
    (m,) = out.masked_spans
    assert out.masked_text == raw.replace("Sarah  Mitchell", m.masked) and raw[m.start:m.end] == "Sarah  Mitchell"
    import app
    (s,) = app._build_mask_response(out, cfg, 1.0).spans
    assert (s.original, s.start, s.end, s.masked) == ("Sarah  Mitchell", m.start, m.end, m.masked)


def test_a_proven_value_is_found_inside_markup_and_links(cfg):
    out = run(make_pipeline(real_regex_layer(cfg), Layer(), cfg), "**ana@example.com** [mail](mailto:bob@example.com)")
    assert "ana@" not in out.masked_text and "bob@" not in out.masked_text and out.masked_text.startswith("**{")
