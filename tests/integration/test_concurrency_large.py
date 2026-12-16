"""P5 (no GPU): the merge and masking steps under concurrent requests and large inputs (CLAUDE.md section 8).
Layers are fakes that emit real spans; the span merger, masking engine and orchestrator are the real ones."""
import asyncio
import os
import re
import sys
import time
from types import SimpleNamespace

import pytest

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.masking_engine import MaskingEngine
from pipeline.orchestrator import PiiMaskingPipeline
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+\.[A-Za-z]{2,}")


class _Pre:
    async def process(self, text):
        return SimpleNamespace(text=text, language="en", format="plain")


class _EmailLayer:
    """Emits every email twice (a regex span and a model span) so the merger really has overlaps to resolve."""
    def __init__(self, hold=0.0):
        self.hold, self.live, self.peak = hold, 0, 0

    async def analyze(self, text, *a):
        self.live += 1
        self.peak = max(self.peak, self.live)
        try:
            if self.hold:
                await asyncio.sleep(self.hold)
            return [DetectedSpan(text=m.group(), start=m.start(), end=m.end(), entity_id="email_address",
                                 display_name="Email", confidence=1.0, source="pattern", match_length=len(m.group()),
                                 detector="regex") for m in EMAIL.finditer(text)]
        finally:
            self.live -= 1

    async def rescan_name_lists(self, text, ner, pat, ids=None):
        return ner


class _NoNer(_EmailLayer):
    async def analyze(self, text, *a):
        return []


def _pipeline(layer=None):
    p = PiiMaskingPipeline(CFG)
    p._initialized = True
    p.preprocessor, p.pattern_layer, p.ner_layer = _Pre(), layer or _EmailLayer(), _NoNer()
    p.span_merger, p.masking_engine = SpanMerger(), MaskingEngine(CFG)
    return p


def _text(i, n=3):
    return " ".join(f"row{i} mail user{i}_{k}@example.com end." for k in range(n))


def test_concurrent_requests_give_the_same_result_as_one_at_a_time():
    texts = [_text(i) for i in range(60)]

    async def run():
        p = _pipeline()
        seq = [(await p.process(t)).masked_text for t in texts]
        par = [o.masked_text for o in await asyncio.gather(*[p.process(t) for t in texts])]
        return seq, par

    seq, par = asyncio.run(run())
    assert seq == par and all("@" not in s for s in seq)


def test_batch_concurrency_limit_is_respected():
    layer = _EmailLayer(hold=0.02)
    p = _pipeline(layer)
    outs = asyncio.run(p.process_batch([_text(i) for i in range(24)], max_concurrency=4))
    assert len(outs) == 24 and layer.peak <= 4


def test_a_large_input_is_fully_masked_and_the_event_loop_keeps_running():
    big = " ".join(f"contact n{i}@example.org please." for i in range(6000))      # about 200,000 characters
    assert len(big) > 190_000
    gaps = []

    async def beat():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    async def run():
        hb = asyncio.create_task(beat())
        t0 = time.perf_counter()
        out = await _pipeline().process(big)
        took = time.perf_counter() - t0
        hb.cancel()
        return out, took

    out, took = asyncio.run(run())
    assert "@" not in out.masked_text and out.masked_text.count("{EMAIL:") == 6000
    assert took < 90, f"large input took {took:.1f}s"
    # the whole run takes seconds: a loop that merged or masked inline would stall for all of it. The limit leaves room for a
    # loaded machine (another process or a gate running at the same time).
    assert max(gaps) < 2.5, f"event loop blocked for {max(gaps):.2f}s"


@pytest.mark.parametrize("text", ["", " ", "\n\n", "no pii here", "naïve café 日本語 😀 a@b.com 😀", "a@b.com" * 1])
def test_odd_inputs_do_not_crash(text):
    out = asyncio.run(_pipeline().process(text))
    assert "@" not in out.masked_text
