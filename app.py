"""HTTP API and test page. Run: uvicorn app:app --port 8000"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from masker.config import load_config
from masker.model import Model
from masker.pipeline import Pipeline
from masker.types import MaskingFailed


STATIC = Path(__file__).parent / "static"


class MaskRequest(BaseModel):
    text: str
    entity_ids: list[str] | None = None      # what to mask (ids of GET /entities); empty or missing = everything


class SpanInfo(BaseModel):
    entity_id: str
    display_name: str
    original: str
    masked: str
    confidence: float
    source: str
    strategy: str = "redact"
    start: int                               # position in the submitted text
    end: int


class MaskResponse(BaseModel):
    masked_text: str
    original_text: str
    spans: list[SpanInfo]
    stats: dict
    response_time_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    config = app.state.config = await asyncio.to_thread(load_config)
    logging.basicConfig(level=config.service.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app.state.pipeline = Pipeline(config, await asyncio.to_thread(Model, config))
    app.state.inflight = 0
    await app.state.pipeline.process("Warm-up: John Smith, john@example.com")      # a model that cannot answer must not look healthy
    yield


app = FastAPI(title="Bright Masker", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@asynccontextmanager
async def _gate(text: str):
    s = app.state.config.service
    if not text.strip():
        raise HTTPException(422, "text must not be empty")
    if len(text) > s.max_text_chars:
        raise HTTPException(422, f"text exceeds {s.max_text_chars:,} characters")
    if s.max_inflight and app.state.inflight >= s.max_inflight:
        raise HTTPException(429, "masker is busy, retry shortly", headers={"Retry-After": str(s.retry_after_sec)})
    app.state.inflight += 1
    try:
        yield
    finally:
        app.state.inflight -= 1


def _selection(ids: list[str] | None) -> frozenset[str] | None:
    selected = frozenset(i for i in ids or [] if i.strip())
    if unknown := sorted(selected - app.state.config.entities.keys()):
        raise HTTPException(422, f"unknown entity_ids={unknown}; see GET /entities")
    return selected or None


@app.post("/mask", response_model=MaskResponse)
async def mask(request: MaskRequest) -> MaskResponse:
    t0 = time.perf_counter()
    s = app.state.config.service
    selected = _selection(request.entity_ids)
    async with _gate(request.text):
        try:
            # shortcut: a model call already running finishes in its thread after a timeout; it only delays later requests
            r = await asyncio.wait_for(app.state.pipeline.process(request.text, selected), s.deadline_sec or None)
        except TimeoutError as exc:
            raise HTTPException(503, "masking took too long", headers={"Retry-After": str(s.retry_after_sec)}) from exc
        except MaskingFailed as exc:
            raise HTTPException(503, f"masking unavailable: {exc}") from exc
    return MaskResponse(masked_text=r.masked_text, original_text=request.text, spans=_span_infos(r), stats=r.stats,
                        response_time_ms=round((time.perf_counter() - t0) * 1000, 2))


def _span_infos(r) -> list[SpanInfo]:
    return [SpanInfo(entity_id=s.entity_id, display_name=app.state.config.entity(s.entity_id).display_name, original=s.text, masked=token, confidence=round(s.confidence, 4),
                     source=s.source, start=s.start, end=s.end) for s, token in zip(r.spans, r.tokens)]


@app.get("/entities")
async def entities() -> dict:
    """Everything the running service can find."""
    c = app.state.config
    return {"categories": c.categories, "entities": [
        {"id": e.id, "display_name": e.display_name, "description": e.description, "token": e.token, "policy": e.policy,
         "category": next((k["id"] for k in c.categories if k["id"] in e.policy), None),
         "found_by": ["model"] * c.model_knows(e) + ["regex"] * e.proven, "on_request_only": e.on_request_only} for e in c.entities.values()]}


@app.get("/health")
async def health() -> dict:
    c = app.state.config
    return {"status": "ok", "model": c.model.name, "model_name": c.model.display_name, "threshold": c.model.threshold, "entities": len(c.entities)}


@app.get("/", include_in_schema=False)
async def page() -> FileResponse:
    return FileResponse(STATIC / "index.html")
