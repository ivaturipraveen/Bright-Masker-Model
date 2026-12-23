"""Regexes for the entities whose format alone proves what they are (card, email, IBAN, keys ...). Runs next to the model."""
from __future__ import annotations

from masker.config import Config
from masker.types import Span


def find_patterns(text: str, config: Config, asked: frozenset[str]) -> list[Span]:
    spans = []
    for e in config.entities.values():
        if e.id not in asked:
            continue
        for rx in e.patterns:
            for m in rx.finditer(text):
                g = 1 if m.lastindex else 0
                if m.group(g):
                    spans.append(Span(m.start(g), m.end(g), m.group(g), e.id, 1.0, "pattern"))
    return spans
