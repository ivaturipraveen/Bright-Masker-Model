"""Stubs shared by the service tests (no GLiNER / spaCy model is loaded). Test files import from here, never from each other."""
from types import SimpleNamespace

from config import AppConfig
from exceptions import LayerFailureError
from pipeline.masking_engine import MaskingEngine
from pipeline.orchestrator import PiiMaskingPipeline
from pipeline.span_merger import SpanMerger


class StubPreprocessor:
    async def process(self, text):
        return SimpleNamespace(text=text, language="en", format="plain")


class StubLayer:
    """A detector layer that returns nothing, or fails on purpose (`fail`, `rescan_fail`)."""

    def __init__(self, fail=False, rescan_fail=False):
        self.fail, self.rescan_fail = fail, rescan_fail

    async def analyze(self, *a):
        if self.fail:
            raise RuntimeError("boom")
        return []

    async def rescan_name_lists(self, text, ner, pat, ids=None):
        if self.rescan_fail:
            raise LayerFailureError("rescan")
        return ner


def make_pipeline(pattern, ner, cfg=None):
    """A pipeline with stubbed preprocessor and the given pattern/NER layers; real merger and masking engine."""
    cfg = cfg or AppConfig()
    p = PiiMaskingPipeline(cfg)
    p._initialized = True
    p.preprocessor, p.pattern_layer, p.ner_layer = StubPreprocessor(), pattern, ner
    p.span_merger, p.masking_engine = SpanMerger(), MaskingEngine(cfg)
    return p
