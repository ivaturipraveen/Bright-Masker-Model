"""BM-162: /mask/stream must obey the same in-flight limit as /mask (429 when full, slot given back when the stream ends)."""
import asyncio

import pytest
from fastapi import HTTPException

import app as appmod
from config import AppConfig, Config


class _FailingPipeline:
    """Holds the request until released, then fails, so the test sees the slot while the work runs."""
    def __init__(self):
        self.started, self.release = asyncio.Event(), asyncio.Event()

    async def process(self, text, progress_queue=None, entity_ids=None):
        self.started.set()
        await self.release.wait()
        raise RuntimeError("boom")


@pytest.fixture
def service(monkeypatch):
    pipe = _FailingPipeline()
    monkeypatch.setattr(appmod, "_pipeline", pipe)
    monkeypatch.setattr(appmod, "_app_config", AppConfig())
    monkeypatch.setattr(appmod, "_settings", Config(mask_max_inflight=1))
    monkeypatch.setattr(appmod, "_inflight", 0)
    return pipe


def test_stream_is_refused_with_429_when_the_limit_is_reached(service, monkeypatch):
    monkeypatch.setattr(appmod, "_inflight", 1)
    with pytest.raises(HTTPException) as e:
        asyncio.run(appmod.mask_text_stream(appmod.MaskRequest(text="Call Leila on 415-555-0132")))
    assert e.value.status_code == 429 and e.value.headers["Retry-After"]


def test_stream_holds_one_slot_while_it_runs_and_gives_it_back(service):
    async def run():
        resp = await appmod.mask_text_stream(appmod.MaskRequest(text="Call Leila on 415-555-0132"))
        events = []

        async def consume():
            async for chunk in resp.body_iterator:
                events.append(chunk)

        reader = asyncio.create_task(consume())
        await asyncio.wait_for(service.started.wait(), 5)
        assert appmod._inflight == 1                              # the running stream holds the slot
        with pytest.raises(HTTPException) as e:                    # so a second one is turned away
            await appmod.mask_text_stream(appmod.MaskRequest(text="another"))
        assert e.value.status_code == 429
        service.release.set()
        await asyncio.wait_for(reader, 5)
        assert any('"error"' in str(c) for c in events)
        assert appmod._inflight == 0                               # slot returned even though the run failed
    asyncio.run(run())
