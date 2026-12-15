"""Hardening tests (BM-007, 012, 013, 017, 018, 039, 040, 041 and span edge whitespace).
Fast: no GLiNER / spaCy model is loaded; layers are stubbed."""
import asyncio
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import app as app_mod
from config import PLACEHOLDER_ENCRYPTION_KEY, AppConfig, Config
from exceptions import ConfigValidationError, LayerFailureError
from fastapi import HTTPException
from models.schemas import DetectedSpan, MaskingStrategy
from pipeline.masking_engine import MaskingEngine
from pipeline.ner_layer import NerLayer
from pipeline.orchestrator import PiiMaskingPipeline
from pipeline.span_merger import SpanMerger
from support import StubLayer, StubPreprocessor, make_pipeline

CFG = AppConfig()


def mk(text, start, entity_id="phone_number", source="pattern", match_length=None):
    return DetectedSpan(text=text, start=start, end=start + len(text), entity_id=entity_id,
                        display_name=entity_id, confidence=1.0, source=source,
                        match_length=len(text) if match_length is None else match_length)


# ── BM-017: a prefix-only capture group masks "VIS" and leaks "-123456" ─────

@pytest.mark.parametrize("entity_id,text,value", [
    ("medical_record_number", "Sample VIS-123456 taken", "VIS-123456"),
    ("health_plan_beneficiary_number", "Plan MED-998877 active", "MED-998877"),
])
def test_prefix_code_regex_captures_the_whole_value(entity_id, text, value):
    hits = [m.group(1) if m.lastindex else m.group()
            for p in CFG.entities_by_id[entity_id].patterns
            for m in re.finditer(p.regex, text, re.IGNORECASE | re.MULTILINE)]
    assert value in hits
    assert value.split("-")[0] not in hits  # the bare prefix must not be the span


def test_no_yaml_pattern_captures_only_a_code_prefix():
    bad = [(e.id, p.regex[:60]) for e in CFG.entities for p in e.patterns
           if re.match(r"^(\\b)?\((?!\?)[A-Z|]+\)-\[", p.regex)]
    assert bad == []


# ── span edge whitespace (a regex span '+1 2347879997 ' ate the next space) ──

def test_span_edges_are_trimmed_and_offsets_stay_consistent():
    text = "to +1 2347879997 ph no."
    out = SpanMerger().merge_all([mk("+1 2347879997 ", 3)], CFG.entities_by_id, text)
    assert len(out) == 1
    s = out[0]
    assert s.text == "+1 2347879997" and text[s.start:s.end] == s.text
    assert s.match_length <= s.end - s.start  # not falsely "anchored"


def test_anchored_span_stays_anchored_after_trim():
    text = "MRN: 4829746 "
    out = SpanMerger().merge_all([mk("4829746 ", 5, "medical_record_number", match_length=13)],
                                 CFG.entities_by_id, text)
    assert out[0].text == "4829746" and out[0].match_length > out[0].end - out[0].start


def test_all_whitespace_span_is_dropped():
    assert SpanMerger().merge_all([mk("   ", 2)], CFG.entities_by_id, "ab   cd") == []


# ── BM-039: a failed layer must not return text as if it were masked ────────

@pytest.mark.parametrize("pattern_fails,ner_fails", [(True, False), (False, True)])
def test_layer_failure_raises_instead_of_returning_unmasked_text(pattern_fails, ner_fails):
    p = make_pipeline(StubLayer(pattern_fails), StubLayer(ner_fails))
    with pytest.raises(LayerFailureError):
        asyncio.run(p.process("John Smith john@example.com"))


def test_healthy_layers_still_work():
    out = asyncio.run(make_pipeline(StubLayer(), StubLayer()).process("nothing here"))
    assert out.masked_text == "nothing here"


def test_ner_chunk_failure_raises():
    layer = NerLayer(CFG)
    layer._model = object()
    layer._predict_chunk = lambda chunk, off: (_ for _ in ()).throw(RuntimeError("cuda oom"))
    with pytest.raises(LayerFailureError):
        asyncio.run(layer.analyze("some text " * 300))


def test_mask_endpoint_returns_503_when_a_layer_failed():
    class P:
        async def process(self, text, **kw):
            raise LayerFailureError("ner layer failed")
    app_mod._pipeline, app_mod._app_config = P(), CFG
    with pytest.raises(HTTPException) as e:
        asyncio.run(app_mod.mask_text(app_mod.MaskRequest(text="hello")))
    assert e.value.status_code == 503


# ── BM-012: missing fine-tuned weights must fail fast, not fall back ────────

def test_missing_fine_tuned_path_fails_fast(tmp_path):
    cfg = AppConfig(settings=Config(fine_tuned_model_path=str(tmp_path / "nope")))
    with pytest.raises(ConfigValidationError, match="nope"):
        NerLayer(cfg)._load_model()


# ── BM-007: placeholder encryption key with an encrypt entity ───────────────

def _cfg_with_encrypt(key):
    cfg = AppConfig(settings=Config(encryption_key=key))
    cfg.entities[0].masking.strategy = MaskingStrategy.ENCRYPT
    return cfg


def test_placeholder_key_with_encrypt_entity_refuses_to_start():
    with pytest.raises(ConfigValidationError, match="ENCRYPTION_KEY"):
        MaskingEngine(_cfg_with_encrypt(PLACEHOLDER_ENCRYPTION_KEY))


def test_real_key_with_encrypt_entity_is_accepted():
    MaskingEngine(_cfg_with_encrypt("k" * 32))


def test_placeholder_key_without_encrypt_entity_is_accepted():
    MaskingEngine(AppConfig(settings=Config(encryption_key=PLACEHOLDER_ENCRYPTION_KEY)))


# ── BM-040: GLiNER work is capped globally, not per request ─────────────────

def test_ner_concurrency_is_capped_across_simultaneous_requests():
    layer = NerLayer(AppConfig(settings=Config(ner_max_concurrency=2)))
    layer._model = object()
    state = {"now": 0, "max": 0}

    def fake(chunk, off):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        time.sleep(0.03)
        state["now"] -= 1
        return []
    layer._predict_chunk = fake

    async def run():
        await asyncio.gather(*[layer.analyze("word " * 800) for _ in range(4)])
    asyncio.run(run())
    assert 1 <= state["max"] <= 2


def test_layer_can_be_reused_across_event_loops():
    # process_sync() starts a new loop per call; a semaphore bound to the first loop would raise.
    layer = NerLayer(AppConfig(settings=Config(ner_max_concurrency=1)))
    layer._model = object()
    layer._predict_chunk = lambda chunk, off: (time.sleep(0.01), [])[1]
    for _ in range(2):
        asyncio.run(layer.analyze("word " * 800))


def test_stream_task_is_cancelled_when_the_client_leaves():
    started, cancelled = asyncio.Event(), []

    class P:
        async def process(self, text, progress_queue=None, entity_ids=None):
            await progress_queue.put({"type": "progress"})
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
    app_mod._pipeline, app_mod._app_config = P(), CFG

    async def run():
        resp = await app_mod.mask_text_stream(app_mod.MaskRequest(text="hello"))
        it = resp.body_iterator
        await it.__anext__()          # first progress event
        await started.wait()
        await it.aclose()             # client disconnects
        await asyncio.sleep(0.05)
    asyncio.run(run())
    assert cancelled == [True]


# ── BM-041: limits come from the environment, defaults unchanged ────────────

def test_config_defaults_are_unchanged():
    c = Config()
    assert (c.gliner_max_chunk_chars, c.gliner_chunk_overlap_chars) == (1200, 100)
    assert (c.presidio_min_score, c.max_text_chars, c.batch_max_concurrency) == (0.6, 500_000, 4)
    assert (c.faker_seed, c.ner_max_concurrency) == (42, 4)


def test_config_limits_are_read_from_the_environment(monkeypatch):
    for k, v in {"GLINER_MAX_CHUNK_CHARS": "900", "GLINER_CHUNK_OVERLAP_CHARS": "50",
                 "PRESIDIO_MIN_SCORE": "0.7", "MAX_TEXT_CHARS": "1000",
                 "BATCH_MAX_CONCURRENCY": "2", "FAKER_SEED": "7", "NER_MAX_CONCURRENCY": "3"}.items():
        monkeypatch.setenv(k, v)
    c = Config()
    assert (c.gliner_max_chunk_chars, c.gliner_chunk_overlap_chars, c.presidio_min_score,
            c.max_text_chars, c.batch_max_concurrency, c.faker_seed, c.ner_max_concurrency) == \
        (900, 50, 0.7, 1000, 2, 7, 3)


# ── BM-013 / BM-018: deployment and test-script hygiene ─────────────────────

def test_dockerfile_installs_the_spacy_model_the_config_uses():
    docker = (ROOT / "Dockerfile").read_text()
    assert f"spacy download {CFG.spacy_model_name}" in docker


def test_no_production_url_hardcoded_in_python_files():
    offenders = []
    for f in ROOT.rglob("*.py"):
        if ".venv" in f.parts or f.resolve() == Path(__file__).resolve() or "train" in f.parts:
            continue
        if "proxy.runpod.net" in f.read_text(errors="ignore"):
            offenders.append(str(f.relative_to(ROOT)))
    assert offenders == []


class _BrokenModel:
    def predict_entities(self, *a, **k):
        raise RuntimeError("model blew up")


def test_ner_group_error_is_not_swallowed_into_no_detections():
    """BM-080: a failed model call used to return [] = 'no PII here' and the text went out unmasked."""
    layer = NerLayer(CFG)
    layer._model = _BrokenModel()
    with pytest.raises(LayerFailureError):
        layer._run_group("John Smith", ["person_name"])


def test_ner_flat_cuda_error_is_not_swallowed_into_no_detections():
    layer = NerLayer(CFG)
    layer._model, layer._flat_labels = _BrokenModel(), ["person_name"]
    with pytest.raises(LayerFailureError):
        layer._run_flat_cuda("John Smith")


def test_ner_analyze_fails_closed_when_the_model_errors_end_to_end():
    layer = NerLayer(CFG)
    layer._model, layer._device = _BrokenModel(), "cpu"
    layer._build_labels()
    with pytest.raises(LayerFailureError):
        asyncio.run(layer.analyze("John Smith lives here"))


def test_cuda_warmup_failure_fails_startup_and_requests_still_fail_closed():
    from exceptions import LayerInitError
    layer = NerLayer(CFG)
    layer._model, layer._device, layer._flat_labels = _BrokenModel(), "cuda", ["person_name"]
    with pytest.raises(LayerInitError):                # fail fast: a GPU that cannot infer must not start "healthy"
        layer._warmup()
    with pytest.raises(LayerFailureError):
        layer._run_flat_cuda("John Smith")
