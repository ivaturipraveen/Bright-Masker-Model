"""BM-189: two async paths ignored their limits under many users.
(a) GET /entities parsed the 2,500-line yaml on the event loop. (b) The name-list re-check ran GLiNER outside the NER concurrency cap."""
import asyncio
import threading
import time

import app as appmod
from config import AppConfig, Config
from pipeline.ner_layer import NerLayer


def test_entities_route_reads_the_registry_off_the_event_loop(monkeypatch):
    seen = []
    monkeypatch.setattr(appmod, "_load_entity_registry", lambda: seen.append(threading.current_thread()) or {"ok": 1})
    result = asyncio.run(appmod.list_entities())
    assert result == {"ok": 1}
    assert seen and seen[0] is not threading.main_thread()


def test_name_list_recheck_respects_the_ner_concurrency_cap(monkeypatch):
    layer = NerLayer(AppConfig(settings=Config(ner_max_concurrency=1)))
    live = peak = 0
    lock = threading.Lock()

    def slow(text, ner, pat, ids):
        nonlocal live, peak
        with lock:
            live += 1; peak = max(peak, live)
        time.sleep(0.15)
        with lock:
            live -= 1
        return ner
    monkeypatch.setattr(layer, "_rescan_name_lists", slow)

    async def run():
        await asyncio.gather(*[layer.rescan_name_lists("x", [], [], None) for _ in range(4)])
    asyncio.run(run())
    assert peak == 1                                   # four requests at once, cap 1: they take turns
