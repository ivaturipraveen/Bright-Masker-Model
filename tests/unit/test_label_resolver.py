"""the label resolver re-asks the NER model "which of these look-alike labels is this span?" and changes a LABEL only.

No GLiNER is loaded: a fake scorer plays the model. Entity ids come from the real entities_config.yaml; the candidate map is a tmp data file.
"""
import asyncio
import json

import pytest

from config import AppConfig, Config
from exceptions import ConfigValidationError
from models.schemas import DetectedSpan
from pipeline.label_resolver import maybe_resolver, LabelResolver

CITY, STREET, ORG, COURT = "city_name", "street_address", "organization_name", "court_name"


def _cfg(tmp_path, candidates=None, **settings):
    path = tmp_path / "cand.json"
    path.write_text(json.dumps({"schema": 1, "profile": "t", "candidates": candidates or {CITY: [STREET, COURT], ORG: [COURT]}}))
    return AppConfig(settings=Config(label_resolver_enabled="1", label_resolver_candidates_path=str(path), **settings))


def _span(cfg, text, value, entity_id, detector="regex"):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity_id,
                        display_name=cfg.entities_by_id[entity_id].display_name, confidence=1.0, source="pattern", detector=detector)


class FakeScorer:
    """Returns, for every window, the entities `answers[label]` = score placed on the whole window centre span."""

    def __init__(self, cfg, answers=None, boom=None, delay=0.0):
        self.cfg, self.answers, self.boom, self.delay, self.calls = cfg, answers or {}, boom, delay, []

    async def __call__(self, windows, labels):
        self.calls.append((list(windows), list(labels)))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.boom:
            raise self.boom
        out = []
        for w in windows:
            out.append([{"start": 0, "end": len(w), "label": self.cfg.entities_by_id[i].gliner_label, "score": sc, "text": w}
                        for i, sc in self.answers.items() if self.cfg.entities_by_id[i].gliner_label in labels])
        return out


def _run(coro):
    return asyncio.run(coro)


TEXT = "Shipping to Springfield Court of Appeals today"


def test_relabels_when_a_look_alike_wins_by_the_margin(tmp_path):
    cfg = _cfg(tmp_path)
    sp = _span(cfg, TEXT, "Springfield", CITY)
    res = LabelResolver(cfg, FakeScorer(cfg, {CITY: 0.2, COURT: 0.9}))
    [out] = _run(res.resolve(TEXT, [sp]))
    assert out.entity_id == COURT and out.display_name == cfg.entities_by_id[COURT].display_name
    assert (out.start, out.end, out.text) == (sp.start, sp.end, sp.text)          # label only: never moves or resizes a mask


def test_keeps_the_label_below_the_margin_and_on_a_tie(tmp_path):
    cfg = _cfg(tmp_path, label_resolver_margin=0.1)
    sp = _span(cfg, TEXT, "Springfield", CITY)
    assert _run(LabelResolver(cfg, FakeScorer(cfg, {CITY: 0.5, COURT: 0.55})).resolve(TEXT, [sp]))[0].entity_id == CITY
    assert _run(LabelResolver(cfg, FakeScorer(cfg, {CITY: 0.5, COURT: 0.5})).resolve(TEXT, [sp]))[0].entity_id == CITY
    assert _run(LabelResolver(cfg, FakeScorer(cfg, {})).resolve(TEXT, [sp]))[0].entity_id == CITY      # model says nothing: keep


def test_never_drops_adds_or_reorders_spans(tmp_path):
    cfg = _cfg(tmp_path)
    spans = [_span(cfg, TEXT, "Springfield", CITY), _span(cfg, TEXT, "today", "date_of_birth") if "date_of_birth" in cfg.entities_by_id else _span(cfg, TEXT, "Shipping", ORG)]
    out = _run(LabelResolver(cfg, FakeScorer(cfg, {CITY: 0.1, COURT: 0.9})).resolve(TEXT, spans))
    assert [(s.start, s.end) for s in out] == [(s.start, s.end) for s in spans]


def test_spans_without_look_alikes_are_untouched_and_not_scored(tmp_path):
    cfg = _cfg(tmp_path)
    sp = _span(cfg, TEXT, "Shipping", "employee_id")
    scorer = FakeScorer(cfg, {COURT: 0.9})
    assert _run(LabelResolver(cfg, scorer).resolve(TEXT, [sp])) == [sp] and scorer.calls == []


def test_window_is_the_span_plus_the_configured_context(tmp_path):
    cfg = _cfg(tmp_path, label_resolver_window_chars=5)
    sp = _span(cfg, TEXT, "Springfield", CITY)
    scorer = FakeScorer(cfg, {})
    _run(LabelResolver(cfg, scorer).resolve(TEXT, [sp]))
    windows, labels = scorer.calls[0]
    assert windows == [TEXT[sp.start - 5:sp.end + 5]]
    assert labels == [cfg.entities_by_id[i].gliner_label for i in (CITY, STREET, COURT)]       # current label first, then the data-file order


def test_never_relabels_into_an_entity_the_caller_did_not_select(tmp_path):
    cfg = _cfg(tmp_path)
    sp = _span(cfg, TEXT, "Springfield", CITY)
    res = LabelResolver(cfg, FakeScorer(cfg, {CITY: 0.1, COURT: 0.9}))
    assert _run(res.resolve(TEXT, [sp], entity_ids={CITY}))[0].entity_id == CITY
    assert _run(res.resolve(TEXT, [sp], entity_ids={CITY, COURT}))[0].entity_id == COURT


def test_a_scorer_error_or_timeout_keeps_every_original_label(tmp_path):
    cfg = _cfg(tmp_path, label_resolver_timeout_s=0.05)
    sp = _span(cfg, TEXT, "Springfield", CITY)
    assert _run(LabelResolver(cfg, FakeScorer(cfg, boom=RuntimeError("gpu"))).resolve(TEXT, [sp])) == [sp]
    assert _run(LabelResolver(cfg, FakeScorer(cfg, {COURT: 0.9}, delay=1.0)).resolve(TEXT, [sp])) == [sp]


def test_a_span_too_long_for_one_model_window_is_skipped(tmp_path):
    cfg = _cfg(tmp_path, gliner_max_chunk_chars=30, label_resolver_window_chars=5)
    sp = _span(cfg, TEXT, "Springfield Court of Appeals", CITY)         # 28 chars + 2 x 5 context > 30
    scorer = FakeScorer(cfg, {COURT: 0.9})
    assert _run(LabelResolver(cfg, scorer).resolve(TEXT, [sp])) == [sp] and scorer.calls == []


def test_the_per_request_cap_leaves_the_rest_unchanged(tmp_path):
    cfg = _cfg(tmp_path, label_resolver_max_spans=1)
    text = "Springfield and Dayton"
    a, b = _span(cfg, text, "Springfield", CITY), _span(cfg, text, "Dayton", CITY)
    out = _run(LabelResolver(cfg, FakeScorer(cfg, {CITY: 0.1, COURT: 0.9})).resolve(text, [a, b]))
    assert [s.entity_id for s in out] == [COURT, CITY]


def test_many_simultaneous_requests_give_the_same_answers_as_one_at_a_time(tmp_path):
    cfg = _cfg(tmp_path)
    res = LabelResolver(cfg, FakeScorer(cfg, {CITY: 0.1, COURT: 0.9}, delay=0.01))
    sp = _span(cfg, TEXT, "Springfield", CITY)
    one = _run(res.resolve(TEXT, [sp]))

    async def many():
        return await asyncio.gather(*[res.resolve(TEXT, [sp]) for _ in range(40)])

    assert all(r == one for r in _run(many()))


def test_empty_input_is_fine(tmp_path):
    cfg = _cfg(tmp_path)
    assert _run(LabelResolver(cfg, FakeScorer(cfg)).resolve("", [])) == []


# ── startup validation: fail fast, never fall back silently ──────────────────────────────────────────────────────────────────────────────

def test_an_unknown_entity_id_in_the_data_file_stops_startup(tmp_path):
    cfg = _cfg(tmp_path, candidates={CITY: ["no_such_entity"]})
    with pytest.raises(ConfigValidationError, match="no_such_entity"):
        LabelResolver(cfg, FakeScorer(cfg))


def test_a_missing_or_malformed_data_file_stops_startup(tmp_path):
    cfg = AppConfig(settings=Config(label_resolver_enabled="1", label_resolver_candidates_path=str(tmp_path / "nope.json")))
    with pytest.raises(ConfigValidationError, match="nope.json"):
        LabelResolver(cfg, FakeScorer(cfg))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": 99, "candidates": {}}))
    with pytest.raises(ConfigValidationError, match="schema"):
        LabelResolver(AppConfig(settings=Config(label_resolver_enabled="1", label_resolver_candidates_path=str(bad))), FakeScorer(cfg))


def test_it_is_off_by_default_and_switching_it_on_needs_no_extra_file():
    from pathlib import Path
    assert Config().label_resolver_enabled is False
    assert maybe_resolver(AppConfig(), FakeScorer(AppConfig())) is None
    on = Config(label_resolver_enabled="1")
    assert on.label_resolver_enabled is True
    assert Path(on.label_resolver_candidates_path).is_file()          # turning it on must not mean a startup failure
    assert maybe_resolver(AppConfig(settings=on), FakeScorer(AppConfig(settings=on))) is not None
