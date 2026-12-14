"""BM-063: span merge and masking are CPU work and must not run on the event loop."""
import asyncio
import threading
import time

from support import StubLayer, make_pipeline


def _run_with_ticker(pipeline):
    loop_thread = {}

    async def main():
        loop_thread["id"] = threading.get_ident()
        ticks = 0
        stop = False

        async def ticker():
            nonlocal ticks
            while not stop:
                await asyncio.sleep(0.01)
                ticks += 1

        t = asyncio.create_task(ticker())
        await pipeline.process("nothing here")
        stop = True
        await t
        return ticks

    return asyncio.run(main()), loop_thread["id"]


def test_merge_runs_off_the_event_loop():
    p = make_pipeline(StubLayer(), StubLayer())
    seen = {}
    orig = p.span_merger.merge_all

    def slow_merge(*a, **k):
        seen["thread"] = threading.get_ident()
        time.sleep(0.3)
        return orig(*a, **k)

    p.span_merger.merge_all = slow_merge
    ticks, loop_id = _run_with_ticker(p)
    assert seen["thread"] != loop_id
    assert ticks >= 10          # the loop kept running during the 0.3 s merge


def test_masking_runs_off_the_event_loop():
    p = make_pipeline(StubLayer(), StubLayer())
    seen = {}
    orig = p.masking_engine.mask

    def slow_mask(*a, **k):
        seen["thread"] = threading.get_ident()
        time.sleep(0.3)
        return orig(*a, **k)

    p.masking_engine.mask = slow_mask
    ticks, loop_id = _run_with_ticker(p)
    assert seen["thread"] != loop_id
    assert ticks >= 10


# ── the engine becomes multi-threaded with the change above: it must stay correct ──
from concurrent.futures import ThreadPoolExecutor

from models.schemas import DetectedSpan, MaskingStrategy
from pipeline.masking_engine import MaskingEngine
from config import AppConfig

CFG = AppConfig()


def _spans(text, ids):
    out, pos = [], 0
    for word, eid in zip(text.split(), ids):
        s = text.index(word, pos); pos = s + len(word)
        out.append(DetectedSpan(text=word, start=s, end=s + len(word), entity_id=eid,
                                display_name=eid, confidence=1.0, source="pattern", match_length=len(word)))
    return out


def test_concurrent_masking_equals_sequential():
    eng = MaskingEngine(CFG)
    ids = ["person_name", "email_address", "person_name"]
    jobs = [(f"Ann{i} a{i}@x.io Bob{i}", ids) for i in range(200)]
    expected = [eng.mask(t, _spans(t, i))[0] for t, i in jobs]
    with ThreadPoolExecutor(16) as ex:
        got = list(ex.map(lambda j: eng.mask(j[0], _spans(*j))[0], jobs))
    assert got == expected


def test_substitute_is_idempotent_across_calls():
    eng = MaskingEngine(CFG)
    cfg = eng._config.entities_by_id["person_name"]
    cfg.masking = cfg.masking.model_copy(update={"strategy": MaskingStrategy.SUBSTITUTE, "format": "{fake_name}"})
    t = "Ann Bob"
    first = eng.mask(t, _spans(t, ["person_name", "person_name"]))[0]
    second = eng.mask(t, _spans(t, ["person_name", "person_name"]))[0]
    assert first == second


def test_preprocessing_runs_off_the_event_loop():
    from pipeline import preprocessor as pre_mod
    p = pre_mod.Preprocessor(CFG)
    seen = {}
    orig = pre_mod.strip_markdown

    def slow(text):
        seen["thread"] = threading.get_ident()
        time.sleep(0.3)
        return orig(text)

    pre_mod.strip_markdown = slow
    try:
        async def main():
            loop_id, ticks, stop = threading.get_ident(), 0, False

            async def ticker():
                nonlocal ticks
                while not stop:
                    await asyncio.sleep(0.01)
                    ticks += 1
            t = asyncio.create_task(ticker())
            await p.process("plain text")
            stop = True
            await t
            return loop_id, ticks
        loop_id, ticks = asyncio.run(main())
    finally:
        pre_mod.strip_markdown = orig
    assert seen["thread"] != loop_id and ticks >= 10
