from __future__ import annotations

import asyncio
import os
import threading
import json
import re
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", message=".*resume_download.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*byte fallback.*", category=UserWarning)

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import DEFAULT_ENTITIES_CONFIG, AppConfig, Config
from exceptions import LayerFailureError
import model_profile
import second_model
from pipeline.orchestrator import PiiMaskingPipeline
from pipeline.pattern_layer import PatternLayer
from utils.logger import configure_logging, get_logger
from utils.pattern_lint import lint_regex, lint_strict

log = get_logger(__name__)

_settings: Config | None = None
_app_config: AppConfig | None = None
_pipeline: PiiMaskingPipeline | None = None
_active: model_profile.ActiveModel | None = None     # BM-140: which model profile the main pipeline runs
_second: second_model.SecondModel | None = None      # BM-139: second model for the side-by-side UI; None = feature off


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _settings, _app_config, _pipeline, _second, _active
    profile_dir = second_model.new_work_dir()          # holds the merged entity file of a profile that adds entities
    env = model_profile.apply_mode(os.environ)         # MODEL_MODE (urchade | nvidia | both); unset = the plain settings (BM-142)
    _active = model_profile.activate(env, Path(profile_dir.name))
    _settings = _active.settings
    configure_logging(_settings.log_level)
    _app_config = AppConfig(settings=_settings)
    _pipeline = PiiMaskingPipeline(_app_config)
    await _pipeline._ensure_initialized()

    ner_model = _settings.fine_tuned_model_path or _settings.gliner_model_name
    log.info(
        "server_ready",
        ner_model=ner_model,
        spacy=_settings.spacy_model_name,
        entities=len(_app_config.entities),
        bright_shield=bool(_settings.bright_shield_base_url),
    )

    if _settings.warmup_text.strip():
        try:
            await _pipeline.process(_settings.warmup_text)
            log.info("warmup_complete")
        except Exception as _e:
            log.warning("warmup_failed", error=str(_e)[:200])

    second_dir = None
    sec = second_model.SecondModelSettings.from_env(env)          # a bad setting stops startup (no silent fallback)
    if sec:
        second_dir = second_model.new_work_dir()
        _second = second_model.build_second_model(sec, _active.base_entities_path, Path(second_dir.name))
        await _second.pipeline._ensure_initialized()
        log.info("second_model_ready", model=str(sec.model_path), entities=len(_second.config.entities), threshold=sec.threshold)
        try:
            await _second.pipeline.process(_settings.warmup_text)
        except Exception as _e:
            log.warning("second_model_warmup_failed", error=str(_e)[:200])

    yield
    _second = None
    profile_dir.cleanup()
    if second_dir is not None:
        second_dir.cleanup()
    log.info("server_shutdown")


app = FastAPI(title="PII Masker API", version="3.1.0", lifespan=lifespan)

_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class MaskRequest(BaseModel):
    text: str
    # Entity ids to mask (see GET /entities). None/omitted = all enabled entities;
    # an empty or all-blank list is treated like None: mask everything (a PII
    # service must not fail open).
    entity_ids: Optional[list[str]] = None


class EntityCreateRequest(BaseModel):
    id: str
    display_name: str
    description: str = ""
    gliner_label: str = ""
    policy: list[str] = ["general"]
    priority: int = 5
    masking_format: str = "[ENTITY {n}]"
    pattern: Optional[str] = None


class SpanInfo(BaseModel):
    entity_id: str
    display_name: str
    original: str
    masked: str
    confidence: float
    source: str
    strategy: str


class MaskResponse(BaseModel):
    masked_text: str
    original_text: str
    spans: list[SpanInfo]
    stats: dict
    response_time_ms: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_mask_response(result, app_config: AppConfig, response_time_ms: float) -> MaskResponse:
    masked_lookup = {(ms.entity_id, ms.original): ms.masked for ms in result.masked_spans}
    spans: list[SpanInfo] = []
    for span in result.detected_spans:
        entity_cfg = app_config.entities_by_id.get(span.entity_id)
        strategy = entity_cfg.masking.strategy.value if entity_cfg else "unknown"
        masked_val = masked_lookup.get((span.entity_id, span.text), span.text)
        spans.append(SpanInfo(
            entity_id=span.entity_id,
            display_name=span.display_name,
            original=span.text,
            masked=masked_val,
            confidence=round(span.confidence, 4),
            source=span.source,
            strategy=strategy,
        ))
    return MaskResponse(
        masked_text=result.masked_text,
        original_text=result.original_text,
        spans=spans,
        stats=result.stats.model_dump(),
        response_time_ms=round(response_time_ms, 2),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def _branding_file(filename: str) -> FileResponse:
    path = _static_dir / filename
    if not path.is_file():
        raise HTTPException(404, f"Missing static asset: {filename}")
    return FileResponse(str(path), media_type="image/webp")


@app.get("/branding/logo.webp", include_in_schema=False)
async def branding_logo():
    return _branding_file("brightcone-logo.webp")


@app.get("/branding/wordmark.webp", include_in_schema=False)
async def branding_wordmark():
    return _branding_file("brightcone-wordmark.webp")


@app.get("/", include_in_schema=False)
async def index():
    html_path = _static_dir / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return JSONResponse({"message": "PII Masker API — see /docs"})


@app.get("/health")
async def health():
    if _app_config is None:
        raise HTTPException(503, "Pipeline not initialized")
    ner_model = _app_config.fine_tuned_model_path or _app_config.gliner_model_name
    return {
        "status": "ok",
        "model_profile": _active.profile.name if _active else None,
        "ner_model": ner_model,
        "spacy_model": _app_config.spacy_model_name,
        "entities_loaded": len(_app_config.entities),
        "ner_threshold": _app_config.gliner_threshold,
        # counters since process start (BM-170, slow patterns): non-zero means look at the ERROR / WARNING logs
        "presidio_errors_total": PatternLayer.presidio_errors_total,
        "slow_pattern_total": PatternLayer.slow_pattern_total,
        "bound_hit_total": PatternLayer.bound_hit_total,
    }


_DEFAULT_REGISTRY = {
    "policy_priority": ["hipaa", "pci_dss", "law_enforcement", "transportation", "general"],
    "categories": [
        {"id": "hipaa", "label": "HIPAA Safe Harbor", "description": "18 PHI identifiers", "icon": "🛡"},
        {"id": "pci_dss", "label": "PCI-DSS v4.0", "description": "Cardholder & authentication data", "icon": "💳"},
        {"id": "general", "label": "General PII", "description": "Credentials & sensitive attributes", "icon": "🔐"},
        {"id": "law_enforcement", "label": "Law Enforcement", "description": "CJIS & criminal justice records", "icon": "⚖"},
        {"id": "transportation", "label": "Transportation", "description": "Vehicle & transit identifiers", "icon": "🚗"},
    ],
}


def _primary_category(policies: list[str], policy_priority: list[str]) -> str:
    for policy in policy_priority:
        if policy in policies:
            return policy
    return policies[0] if policies else "general"


def _load_entity_registry() -> dict:
    if _app_config is None or _settings is None:
        raise HTTPException(503, "Pipeline not initialized")

    path = Path(_settings.entities_config_path)
    if not path.is_file():
        raise HTTPException(500, f"entities config not found: {path}")

    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    registry = {**_DEFAULT_REGISTRY, **(data.get("registry") or {})}
    policy_priority = registry.get("policy_priority") or _DEFAULT_REGISTRY["policy_priority"]
    categories = registry.get("categories") or _DEFAULT_REGISTRY["categories"]

    global_cfg = data.get("global", {})
    active_policies: set[str] = set(global_cfg.get("enabled_policies") or [])

    entities_out: list[dict] = []
    for raw in data.get("entities") or []:
        policies = raw.get("policy") or ["general"]
        masking = raw.get("masking") or {}
        enabled = bool(raw.get("enabled", True))
        policy_ok = not active_policies or bool(set(policies) & active_policies)
        entities_out.append({
            "id": raw.get("id", ""),
            "display_name": raw.get("display_name", ""),
            "description": raw.get("description", ""),
            "policy": policies,
            "category": _primary_category(policies, policy_priority),
            "priority": raw.get("priority", 5),
            "enabled": enabled,
            "is_active": enabled and policy_ok,
            "gliner_label": raw.get("gliner_label"),
            "has_pattern": bool(raw.get("patterns")),
            "has_presidio": bool(raw.get("presidio_type")),
            "has_gliner": bool(raw.get("gliner_label")),
            "strategy": masking.get("strategy", "redact"),
            "format": masking.get("format", ""),
            "pattern_count": len(raw.get("patterns") or []),
        })

    active_count = sum(1 for e in entities_out if e["is_active"])
    by_category: dict[str, int] = {}
    for e in entities_out:
        by_category[e["category"]] = by_category.get(e["category"], 0) + 1

    return {
        "entities": entities_out,
        "categories": categories,
        "policy_priority": policy_priority,
        "total": len(entities_out),
        "active_count": active_count,
        "enabled_count": sum(1 for e in entities_out if e["enabled"]),
        "by_category": by_category,
        "pipeline_loaded": len(_app_config.entities),
    }


@app.get("/entities")
async def list_entities():
    return await asyncio.to_thread(_load_entity_registry)      # parses the yaml: not on the event loop (BM-189)


def _append_entity_to_yaml(req: EntityCreateRequest) -> None:
    """Append a new entity block to entities_config.yaml.

    The entities list sits at column 0 (`- id:`) with keys indented by 2.
    Strings go through json.dumps (valid YAML double-quoted scalars) so quotes,
    colons and backslashes can't break the file. The result is parsed before
    anything is written, so a bad request can't leave a config that won't load.
    """
    config_path = Path(_settings.entities_config_path) if _settings else DEFAULT_ENTITIES_CONFIG
    label = req.gliner_label or req.display_name
    q = json.dumps

    lines = [
        f"- id: {req.id}",
        f"  display_name: {q(req.display_name)}",
    ]
    if req.description:
        lines.append(f"  description: {q(req.description)}")
    lines.append(f"  policy: [{', '.join(q(p) for p in req.policy)}]")
    lines.append("  enabled: true")
    lines.append(f"  priority: {req.priority}")
    lines.append(f"  gliner_label: {q(label)}")
    if req.pattern:
        lines.append("  patterns:")
        lines.append(f"  - {q(req.pattern)}")
    lines.append("  masking:")
    lines.append("    strategy: redact")
    lines.append(f"    format: {q(req.masking_format)}")

    existing = config_path.read_text(encoding="utf-8")
    if any(e.get("id") == req.id for e in (yaml.safe_load(existing) or {}).get("entities", [])):
        raise EntityExistsError(req.id)   # the file, not memory, is the truth (BM-075)
    block = ("" if existing.endswith("\n") else "\n") + "\n".join(lines) + "\n"
    parsed = yaml.safe_load(existing + block)  # raises on bad yaml, nothing written yet
    if parsed["entities"][-1].get("id") != req.id:
        raise ValueError("new entity block was not appended to the entities list")
    # temp file in the same folder + os.replace: a crash or full disk can never leave a half-written config
    tmp = config_path.with_name(config_path.name + ".tmp")
    try:
        tmp.write_text(existing + block, encoding="utf-8")
        os.replace(tmp, config_path)
    finally:
        tmp.unlink(missing_ok=True)


def _reload_entity_config_sync() -> None:
    """Reload entities from disk and rebuild NER label groups."""
    if _app_config is None or _pipeline is None:
        return
    _app_config.load()
    if _pipeline.ner_layer is not None:
        _pipeline.ner_layer._build_labels()


async def _reload_entity_config() -> None:
    await asyncio.to_thread(_reload_entity_config_sync)


class EntityExistsError(ValueError):
    """An entity with this id is already in the config file."""


# One writer at a time (BM-075). A thread lock, not an asyncio lock: the work runs in a worker thread
# and the lock must not depend on which event loop is running.
_entities_write_lock = threading.Lock()


def _save_entity(req: EntityCreateRequest) -> None:
    with _entities_write_lock:
        _append_entity_to_yaml(req)
        _reload_entity_config_sync()


@app.post("/api/entities")
async def create_entity(req: EntityCreateRequest):
    if _app_config is None or _settings is None:
        raise HTTPException(503, "Pipeline not initialized")
    if _active is not None and _active.profile.merges_entities:
        # The running list is a merged copy; a saved entity would go to that copy and vanish at restart.
        raise HTTPException(409, f"Creating entities is not available while model profile '{_active.profile.name}' is active; use the urchade profile or edit the yaml files")

    if not re.match(r'^[a-z][a-z0-9_]{1,63}$', req.id):
        raise HTTPException(400, "id must be lowercase letters/digits/underscores, start with a letter, 2-64 chars")
    if not req.display_name.strip():
        raise HTTPException(400, "display_name is required")

    if req.pattern:
        # Same flags the pattern layer uses; reject now instead of saving a pattern
        # that logs custom_pattern_error on every /mask call and never matches.
        try:
            re.compile(req.pattern, re.IGNORECASE | re.MULTILINE)
        except re.error as exc:
            raise HTTPException(400, f"invalid regex pattern: {exc}")
        # Same linear-time rule as the startup lint, so a saved pattern can never stop the next start (BM-149).
        g = _app_config.global_config
        problems = lint_regex(req.pattern, g.pattern_max_width, g.pattern_nested_product_max) + lint_strict(req.pattern)   # client patterns are untimed: strict (BM-185)
        if problems:
            raise HTTPException(400, "pattern rejected: " + "; ".join(problems))

    try:
        await asyncio.to_thread(_save_entity, req)
    except EntityExistsError:
        raise HTTPException(409, f"Entity '{req.id}' already exists")
    except Exception as exc:
        raise HTTPException(500, f"Failed to save entity: {exc}") from exc

    return {
        "status": "created",
        "id": req.id,
        "total_entities": len(_app_config.entities),
    }


def _resolve_entity_selection(request: "MaskRequest", app_config: Optional[AppConfig] = None) -> Optional[set[str]]:
    """Turn entity_ids into a set of ids; 400 on any unknown id.
    None, [] and [""] (Swagger's default) all mean "no selection": mask everything."""
    if request.entity_ids is None:
        return None
    limit = (app_config or _app_config).entity_ids_max
    if len(request.entity_ids) > limit:
        raise HTTPException(422, f"entity_ids has {len(request.entity_ids)} items; the limit is {limit}")
    selected = {i for i in request.entity_ids if i.strip()}
    if not selected:
        return None
    unknown = sorted(selected - (app_config or _app_config).entities_by_id.keys())
    if unknown:
        raise HTTPException(400, f"unknown entity_ids={unknown}; see GET /entities")
    return selected


def _max_text_chars() -> int:
    if _settings is None:
        return 500_000
    return _settings.max_text_chars


@app.get("/api/config")
async def api_config():
    """Public UI settings (labels, proxy path, comparison flags) — all from .env."""
    settings = _settings or Config()
    entity_count = len(_app_config.entities) if _app_config else 0
    local_desc = settings.local_model_desc or (
        f"{entity_count} entity types · local inference · no LLM" if entity_count else "Local inference"
    )

    sec = _second.settings if _second else None
    prof = _active.profile if _active else None
    main_name = prof.display_name if prof else settings.local_model_name
    main_badge = prof.badge if prof else settings.local_model_badge
    bright_shield = bool(settings.bright_shield_base_url and settings.bright_shield_proxy_enabled)
    return {
        "app_title": settings.app_title,
        "page_title": settings.page_title,
        "comparison_subtitle": (f"Side-by-side: {sec.main_name or main_name} vs. {sec.name} — same input, both in parallel." if sec else settings.comparison_subtitle),
        "local_model_name": (sec.main_name if sec else "") or main_name,
        "local_model_badge": (sec.main_badge if sec else "") or main_badge,
        "local_model_desc": local_desc,
        "remote_model_name": sec.name if sec else settings.remote_model_name,
        "remote_model_badge": sec.badge if sec else settings.remote_model_badge,
        "remote_model_desc": (f"{len(_second.config.entities)} entity types · {sec.desc}" if sec else settings.remote_model_desc),
        "remote_model_offline_label": (f"{sec.name} · offline" if sec else settings.remote_model_offline_label),
        "remote_mask_path": "/second/mask" if sec else f"{settings.bright_shield_proxy_path}/mask",
        "remote_health_path": "/second/health" if sec else f"{settings.bright_shield_proxy_path}/health",
        "entity_count": entity_count,
        "bright_shield_proxy_path": settings.bright_shield_proxy_path,
        "comparison_enabled": bool(sec) or bright_shield,
        "ui_health_timeout_ms": settings.ui_health_timeout_ms,
    }


_inflight = 0   # /mask requests being processed or waiting; only touched on the event loop, so no lock is needed


def _reject_if_full(limit: int) -> None:
    if limit > 0 and _inflight >= limit:
        raise HTTPException(429, "masker is busy, retry shortly", headers={"Retry-After": str(_retry_after_sec())})


@asynccontextmanager
async def _admit(limit: int):
    """Bound how many requests wait for the model (BM-141). Over the limit: 429 now, not a minute of queueing.
    limit <= 0 means unlimited (the old behaviour)."""
    global _inflight
    _reject_if_full(limit)
    _inflight += 1
    try:
        yield
    finally:
        _inflight -= 1


def _retry_after_sec() -> int:
    return (_settings or Config()).mask_retry_after_sec


def _max_inflight() -> int:
    return 0 if _settings is None else _settings.mask_max_inflight


async def _mask_with(pipeline: PiiMaskingPipeline, app_config: AppConfig, request: MaskRequest) -> MaskResponse:
    if not request.text.strip():
        raise HTTPException(400, "text must not be empty")
    max_chars = _max_text_chars()
    if len(request.text) > max_chars:
        raise HTTPException(413, f"text exceeds {max_chars:,} characters")

    selected = _resolve_entity_selection(request, app_config)
    t0 = time.perf_counter()
    try:
        async with _admit(_max_inflight()):
            result = await pipeline.process(request.text, entity_ids=selected)
    except LayerFailureError as exc:
        # Never return text as masked when a detection layer failed (BM-039).
        raise HTTPException(503, f"masking unavailable: {exc}") from exc
    return _build_mask_response(result, app_config, (time.perf_counter() - t0) * 1000)


@app.post("/mask", response_model=MaskResponse)
async def mask_text(request: MaskRequest):
    if _pipeline is None or _app_config is None:
        raise HTTPException(503, "Pipeline not initialized")
    return await _mask_with(_pipeline, _app_config, request)


@app.post("/second/mask", response_model=MaskResponse)
async def mask_text_second(request: MaskRequest):
    """Same as /mask, with the second model (BM-139). 503 when that feature is off."""
    if _second is None:
        raise HTTPException(503, "Second model is not enabled (set SECOND_MODEL_PATH)")
    return await _mask_with(_second.pipeline, _second.config, request)


@app.get("/second/health")
async def second_health():
    if _second is None:
        raise HTTPException(503, "Second model is not enabled (set SECOND_MODEL_PATH)")
    cfg = _second.config
    return {"status": "ok", "ner_model": cfg.fine_tuned_model_path, "spacy_model": cfg.spacy_model_name,
            "entities_loaded": len(cfg.entities), "ner_threshold": cfg.gliner_threshold}


def _register_bright_shield_proxy_routes(application: FastAPI, settings: Config) -> None:
    if not settings.bright_shield_base_url or not settings.bright_shield_proxy_enabled:
        return

    base_url = settings.bright_shield_base_url
    proxy_path = settings.bright_shield_proxy_path
    health_timeout = settings.bright_shield_health_timeout_sec
    mask_timeout = settings.bright_shield_mask_timeout_sec

    @application.get(f"{proxy_path}/health", include_in_schema=False)
    async def proxy_bright_shield_health():
        """Proxy the Bright Shield health check to avoid CORS issues in the browser."""
        try:
            async with httpx.AsyncClient(timeout=health_timeout) as client:
                r = await client.get(f"{base_url}/health")
                return JSONResponse(content=r.json(), status_code=r.status_code)
        except Exception as e:
            raise HTTPException(502, f"Bright Shield unreachable: {e}") from e

    @application.post(f"{proxy_path}/mask", include_in_schema=False)
    async def proxy_bright_shield_mask(request: Request):
        """Proxy mask requests to Bright Shield and normalise to the local /mask response shape."""
        body = await request.body()
        try:
            payload = json.loads(body)
            original_text: str = payload.get("text", "")
            t0 = time.perf_counter()
            async with httpx.AsyncClient(timeout=mask_timeout) as client:
                r = await client.post(
                    f"{base_url}/rpc/text-detect",
                    json={"text": original_text, "aggregate_entities": True},
                    headers={"Content-Type": "application/json"},
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if r.status_code != 200:
                return JSONResponse(content=r.json(), status_code=r.status_code)

            results = r.json().get("results", [])

            # Build spans in the same shape renderPanel/buildDiff expect
            spans = [
                {
                    "entity_id": res.get("entity_type", "Unknown").lower().replace(" ", "_"),
                    "display_name": res.get("entity_type", "Unknown"),
                    "original": res.get("entity_text", ""),
                    "masked": f"[{res.get('entity_type', 'UNKNOWN').upper()}]",
                    "confidence": round(res.get("score", 0.0), 4),
                    "source": "bright_shield",
                    "strategy": "redact",
                }
                for res in results
            ]

            # Apply masks right-to-left to preserve character offsets
            masked_text = original_text
            for res in sorted(results, key=lambda x: x.get("start", 0), reverse=True):
                start, end = res.get("start", 0), res.get("end", 0)
                label = f"[{res.get('entity_type', 'UNKNOWN').upper()}]"
                masked_text = masked_text[:start] + label + masked_text[end:]

            return JSONResponse(content={
                "masked_text": masked_text,
                "original_text": original_text,
                "spans": spans,
                "stats": {"spans_total": len(spans), "language": "en"},
                "response_time_ms": round(elapsed_ms, 2),
            })
        except httpx.TimeoutException as e:
            raise HTTPException(504, "Bright Shield request timed out") from e
        except Exception as e:
            raise HTTPException(502, f"Bright Shield unreachable: {e}") from e


_bootstrap_settings = Config()
_register_bright_shield_proxy_routes(app, _bootstrap_settings)


@app.post("/mask/stream")
async def mask_text_stream(request: MaskRequest):
    """SSE — streams per-step progress then final result."""
    if _pipeline is None or _app_config is None:
        raise HTTPException(503, "Pipeline not initialized")
    if not request.text.strip():
        raise HTTPException(400, "text must not be empty")
    max_chars = _max_text_chars()
    if len(request.text) > max_chars:
        raise HTTPException(413, f"text exceeds {max_chars:,} characters")

    selected = _resolve_entity_selection(request)
    _reject_if_full(_max_inflight())          # a real 429 before the stream starts (BM-162); the slot itself is taken in _run
    queue: asyncio.Queue = asyncio.Queue()
    result_holder: list = []
    error_holder: list = []

    async def _run() -> None:
        try:
            async with _admit(_max_inflight()):
                res = await _pipeline.process(request.text, progress_queue=queue, entity_ids=selected)
            result_holder.append(res)
        except Exception as exc:
            error_holder.append(exc)
        finally:
            await queue.put(None)

    async def generate():
        t0 = time.perf_counter()
        task = asyncio.create_task(_run())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            # Client left (or we finished): do not keep masking for nobody (BM-040).
            if not task.done():
                task.cancel()

        if error_holder:
            yield f"data: {json.dumps({'type': 'error', 'message': str(error_holder[0])})}\n\n"
            return

        if result_holder:
            response_time_ms = (time.perf_counter() - t0) * 1000
            resp = _build_mask_response(result_holder[0], _app_config, response_time_ms)
            yield f"data: {json.dumps({'type': 'complete', 'result': resp.model_dump()})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
