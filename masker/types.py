from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    start: int
    end: int                # exclusive
    text: str
    entity_id: str
    confidence: float
    source: str             # "pattern" (regex) or "ner" (the model)


class MaskingFailed(Exception):
    """A step failed. The text must never be returned as if it were masked; the API answers 503."""
