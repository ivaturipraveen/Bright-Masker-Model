"""BM-141: the service must bound how many /mask requests wait for the model (CLAUDE.md section 8):
over the limit it answers 429 with Retry-After instead of queueing without end. Limit 0 = off (the old behaviour)."""
import asyncio

import pytest
from fastapi import HTTPException

import app as appmod
from config import Config


def test_request_over_the_limit_gets_429_and_slots_are_released():
    async def run():
        async with appmod._admit(2):
            async with appmod._admit(2):
                with pytest.raises(HTTPException) as e:
                    async with appmod._admit(2):
                        pass
                assert e.value.status_code == 429
                assert e.value.headers["Retry-After"]
        async with appmod._admit(2):          # both slots were given back
            pass
        assert appmod._inflight == 0
    asyncio.run(run())


def test_a_failing_request_still_gives_its_slot_back():
    async def run():
        with pytest.raises(ValueError):
            async with appmod._admit(1):
                raise ValueError("boom")
        async with appmod._admit(1):
            pass
    asyncio.run(run())


def test_limit_zero_means_unlimited():
    async def run():
        async with appmod._admit(0):
            async with appmod._admit(0):
                async with appmod._admit(0):
                    pass
    asyncio.run(run())


def test_setting_defaults_to_off_and_reads_the_environment(monkeypatch):
    monkeypatch.delenv("MASK_MAX_INFLIGHT", raising=False)
    assert Config().mask_max_inflight == 0
    monkeypatch.setenv("MASK_MAX_INFLIGHT", "7")
    assert Config().mask_max_inflight == 7


def test_retry_after_is_a_setting_not_a_fixed_number(monkeypatch):
    monkeypatch.setattr(appmod, "_settings", Config(mask_retry_after_sec=7))
    async def run():
        async with appmod._admit(1):
            with pytest.raises(HTTPException) as e:
                async with appmod._admit(1):
                    pass
            assert e.value.headers["Retry-After"] == "7"
    asyncio.run(run())
    assert Config().mask_retry_after_sec == 2        # default unchanged
