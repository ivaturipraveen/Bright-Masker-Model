"""BM-191 step 2: the pattern layer (regex + Presidio) run only for the entities a request needs gives EXACTLY the spans the full run gives for those
entities. One entity's result does not depend on another's, so this is a pure speed-up. Real rows from the repo's 100-row set, not mocks."""
import asyncio
import csv
import random
from pathlib import Path

import pytest

from config import AppConfig
from pipeline.pattern_layer import PatternLayer

ROWS = [r["Original Query"] for r in csv.DictReader(open(Path(__file__).resolve().parents[1] / "fixtures" / "validation_dataset.csv", encoding="utf-8"))][:12]
CFG = AppConfig()
LAYER = PatternLayer(CFG)
IDS = sorted(CFG.entities_by_id)


def _key(spans):
    return sorted((s.start, s.end, s.entity_id, s.source, s.detector, s.text) for s in spans)


def _subsets():
    rng = random.Random(20261215)
    out = [frozenset(rng.sample(IDS, rng.randint(3, 30))) for _ in range(4)]
    present = {s.entity_id for t in ROWS for s in asyncio.run(LAYER.analyze(t, "en"))}
    out.append(frozenset(sorted(present)[:8]))                                      # entities that actually occur in these rows
    return out


SUBSETS = _subsets()


@pytest.mark.parametrize("text", ROWS)
def test_subset_run_equals_full_run_filtered(text):
    full = asyncio.run(LAYER.analyze(text, "en"))
    for sel in SUBSETS:
        got = asyncio.run(LAYER.analyze(text, "en", sel))
        assert _key(got) == _key([s for s in full if s.entity_id in sel])


def test_none_means_the_full_run():
    t = ROWS[0]
    assert _key(asyncio.run(LAYER.analyze(t, "en", None))) == _key(asyncio.run(LAYER.analyze(t, "en")))


def test_presidio_is_not_called_when_no_selected_entity_uses_it(monkeypatch):
    calls = []
    orig = LAYER._analyzer.analyze
    monkeypatch.setattr(LAYER._analyzer, "analyze", lambda **kw: calls.append(kw) or orig(**kw))
    no_presidio = frozenset(i for i in IDS if i not in set(CFG.presidio_entity_map.values()))
    asyncio.run(LAYER.analyze(ROWS[0], "en", frozenset(list(no_presidio)[:5])))
    assert calls == []                                                               # an empty `entities=` would mean "all" to Presidio
    asyncio.run(LAYER.analyze(ROWS[0], "en", frozenset(CFG.presidio_entity_map.values())))
    assert calls and set(calls[0]["entities"]) == set(CFG.presidio_entity_map)


def test_only_the_selected_entities_patterns_run(monkeypatch):
    seen = set()
    import pipeline.pattern_layer as pl
    orig = pl._compiled
    monkeypatch.setattr(pl, "_compiled", lambda regex, sensitive: seen.add(regex) or orig(regex, sensitive))
    sel = frozenset({"email_address"})
    asyncio.run(LAYER.analyze(ROWS[0], "en", sel))
    own = {spec.regex for spec in CFG.entities_by_id["email_address"].patterns}
    assert seen <= own and seen
