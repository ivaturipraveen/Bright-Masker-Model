"""BM-190 (3): the pattern layer made a new ThreadPoolExecutor on every request (100 users = about 200 threads created and torn down).
Now the two detectors run on the event loop's shared thread pool, so a request creates no pool of its own."""
import asyncio
import concurrent.futures

from config import AppConfig
from pipeline.pattern_layer import PatternLayer

LAYER = PatternLayer(AppConfig())
TEXT = "Contact Maria Gonzalez at maria.g@example.com or 415-555-0198, SSN 123-45-6789."


def test_a_request_creates_no_thread_pool_of_its_own(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("PatternLayer built its own ThreadPoolExecutor")

    async def run():
        await asyncio.to_thread(int)                     # the loop's shared pool exists before the guard goes on
        monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", forbidden)
        return await LAYER.analyze(TEXT, "en")
    spans = asyncio.run(run())
    assert {"email_address", "ssn"} <= {s.entity_id for s in spans}


def test_many_simultaneous_requests_give_the_same_spans_as_one():
    key = lambda spans: sorted((s.start, s.end, s.entity_id, s.detector) for s in spans)
    one = key(asyncio.run(LAYER.analyze(TEXT, "en")))

    async def many():
        return await asyncio.gather(*[LAYER.analyze(TEXT, "en") for _ in range(16)])
    assert all(key(r) == one for r in asyncio.run(many()))
