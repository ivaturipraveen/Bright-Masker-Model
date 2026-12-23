"""The fine-tuned GLiNER model. It is asked for the labels a request needs and returns spans with scores."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from masker.config import Config, ConfigError, ROOT
from masker.types import MaskingFailed, Span

log = logging.getLogger(__name__)


def chunk_text(text: str, size: int, overlap: int) -> list[tuple[str, int]]:
    """Overlapping pieces cut at spaces, as (piece, start offset)."""
    chunks, start = [], 0
    while start + size < len(text):
        cut = text.rfind(" ", start + size // 2, start + size)
        cut = start + size if cut == -1 else cut + 1
        chunks.append((text[start:cut], start))
        start = max(cut - overlap, start + 1)
    return chunks + [(text[start:], start)]


class Model:
    def __init__(self, config: Config, gliner=None) -> None:
        self._s, self._path, self._threshold = config.service, ROOT / config.model.path, config.model.threshold
        self._labels = {e.id: e.gliner_label for e in config.entities.values() if config.model_knows(e)}
        self._id_of = {label: i for i, label in self._labels.items()}
        grouped = [[i for i in g if i in self._labels] for g in config.label_groups]
        size = self._s.max_labels_per_call
        rest = [i for i in self._labels if not any(i in g for g in grouped)]
        self._groups = [g for g in grouped if g] + [rest[i:i + size] for i in range(0, len(rest), size)]
        self._slots = asyncio.Semaphore(self._s.model_concurrency)      # one limit for all requests
        self._pool = ThreadPoolExecutor(min(len(self._groups), os.cpu_count() or 4), thread_name_prefix="model")
        self.device = "cpu"
        self._gliner = gliner or self._load()

    def _load(self):
        if not self._path.is_dir():
            raise ConfigError(f"no model weights at {self._path}; see README.md, 'Model weights'")
        import torch
        from gliner import GLiNER
        self.device = self._s.device or ("cuda" if torch.cuda.is_available() else "cpu")
        gliner = GLiNER.from_pretrained(str(self._path))
        gliner.to(self.device)
        gliner.eval()                                                    # no dropout: same text, same answer
        if self.device == "cuda":
            gliner.half()
        log.info("model loaded from %s on %s", self._path, self.device)
        return gliner

    def _ask(self, text: str, labels: list[str]) -> list[dict]:
        ctx = contextlib.nullcontext()
        if self.device == "cuda":
            import torch
            ctx = torch.autocast("cuda", dtype=torch.float16)
        with ctx:
            return self._gliner.predict_entities(text, labels, threshold=self._threshold)

    def _predict(self, text: str, offset: int, asked: frozenset[str]) -> list[Span]:
        groups = [g for g in ([self._labels[i] for i in ids if i in asked] for ids in self._groups) if g]
        if self.device == "cuda":
            groups = [[label for g in groups for label in g]] if groups else []
        found = [f for part in self._pool.map(lambda g: self._ask(text, g), groups) for f in part]
        return [Span(offset + f["start"], offset + f["end"], f["text"], self._id_of[f["label"]], float(f["score"]), "ner") for f in found]

    async def _run(self, text: str, offset: int, asked: frozenset[str]) -> list[Span]:
        async with self._slots:
            try:
                return await asyncio.to_thread(self._predict, text, offset, asked)
            except Exception as exc:                                     # an empty answer would read as "nothing private here"
                raise MaskingFailed(f"model call failed: {type(exc).__name__}") from exc

    async def find(self, text: str, asked: frozenset[str]) -> list[Span]:
        parts = await asyncio.gather(*[self._run(c, off, asked) for c, off in chunk_text(text, self._s.chunk_chars, self._s.chunk_overlap_chars)])
        best: dict[tuple, Span] = {}
        for s in (s for part in parts for s in part):                    # the overlap of two pieces is read twice: keep the better score
            key = (s.start, s.end, s.entity_id)
            if key not in best or best[key].confidence < s.confidence:
                best[key] = s
        return list(best.values())

    async def ask_again(self, text: str, regions: list[tuple[int, int, str]], asked: frozenset[str]) -> list[Span]:
        """Read short leftover pieces again with some text around them; only answers inside a piece count."""
        pad = self._s.leftover_context_chars

        async def one(a: int, b: int) -> list[Span]:
            lo = max(0, a - pad)
            return [s for s in await self._run(text[lo:b + pad], lo, asked) if a <= s.start and s.end <= b]

        return [s for part in await asyncio.gather(*[one(a, b) for a, b, _ in regions]) for s in part]
