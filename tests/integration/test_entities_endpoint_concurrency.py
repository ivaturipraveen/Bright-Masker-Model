"""BM-075: two simultaneous POST /api/entities with the same id must create ONE entity, not two."""
import asyncio
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[2]
import app as app_mod  # noqa: E402
from config import AppConfig, Config  # noqa: E402


@pytest.fixture
def live_config(tmp_path, monkeypatch):
    dst = tmp_path / "entities_config.yaml"
    shutil.copy(ROOT / "entities_config.yaml", dst)
    settings = Config(entities_config_path=dst)
    monkeypatch.setattr(app_mod, "_settings", settings)
    monkeypatch.setattr(app_mod, "_app_config", AppConfig(settings=settings))
    monkeypatch.setattr(app_mod, "_pipeline", None)
    return dst


def _req(eid="race_code"):
    return app_mod.EntityCreateRequest(id=eid, display_name="Race Code", masking_format="[RACE {n}]")


def _ids(path):
    return [e["id"] for e in yaml.safe_load(path.read_text(encoding="utf-8"))["entities"]]


def test_same_id_twice_at_once_creates_one_entity(live_config):
    async def both():
        return await asyncio.gather(app_mod.create_entity(_req()), app_mod.create_entity(_req()), return_exceptions=True)

    results = asyncio.run(both())
    codes = sorted(getattr(r, "status_code", 200) for r in results)
    assert codes == [200, 409]
    assert _ids(live_config).count("race_code") == 1


def test_different_ids_at_once_both_succeed_and_the_file_stays_valid(live_config):
    async def both():
        return await asyncio.gather(app_mod.create_entity(_req("race_a")), app_mod.create_entity(_req("race_b")))

    asyncio.run(both())
    ids = _ids(live_config)
    assert ids.count("race_a") == 1 and ids.count("race_b") == 1
    assert len(ids) == len(set(ids))


def test_a_failed_write_leaves_the_file_untouched(live_config, monkeypatch):
    before = live_config.read_text(encoding="utf-8")
    monkeypatch.setattr(app_mod.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(app_mod.create_entity(_req("never_saved")))
    assert exc.value.status_code == 500
    assert live_config.read_text(encoding="utf-8") == before
    assert not list(live_config.parent.glob("*.tmp"))   # no half-written leftovers
