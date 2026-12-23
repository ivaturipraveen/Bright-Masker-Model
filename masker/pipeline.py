"""The journey of one message: read -> regex + model (same time) -> check -> merge -> repeats -> mask the original -> self-check."""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, replace

from masker.config import Config
from masker.merge import add_repeats, merge
from masker.model import Model
from masker.patterns import find_patterns
from masker.text import Reading, read
from masker.types import MaskingFailed, Span

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Result:
    masked_text: str
    spans: list[Span]               # positions and text are of the original text
    tokens: list[str]               # what replaced each span
    stats: dict


class Pipeline:
    def __init__(self, config: Config, model: Model) -> None:
        self._config, self._entities, self._model = config, config.entities | {config.fallback_entity.id: config.fallback_entity}, model
        self._window = config.service.context_chars_before, config.service.context_chars_after
        self._titles = {e.id: re.compile(rf"^(?:{'|'.join(map(re.escape, sorted(e.strip_leading_words, key=len, reverse=True)))})\.?\s+", re.IGNORECASE)
                        for e in config.entities.values() if e.strip_leading_words}

    async def process(self, raw: str, selected: frozenset[str] | None = None) -> Result:
        t0 = time.perf_counter()
        asked = self._config.asked(selected)
        try:
            reading = await asyncio.to_thread(read, raw)
            text = reading.text
            patterns, model = await asyncio.gather(asyncio.to_thread(find_patterns, text, self._config, asked),
                                                   self._model.find(text, asked))
            spans = await self._settle(text, self._one_line(patterns + model), asked)
            masked, tokens, spans = self._mask(raw, reading, spans)
            await asyncio.to_thread(self._self_check, raw, spans, asked)
        except MaskingFailed:
            raise
        except Exception as exc:                          # any broken step fails the request: never unmasked text that looks masked
            raise MaskingFailed(f"{type(exc).__name__} while masking") from exc
        stats = {"total_ms": round((time.perf_counter() - t0) * 1000, 1), "spans_pattern": len(patterns), "spans_ner": len(model), "spans_total": len(spans)}
        log.info("masked chars=%d %s", len(raw), stats)   # counts only: never log text or values
        return Result(masked, spans, tokens, stats)

    async def _settle(self, text: str, spans: list[Span], asked: frozenset[str]) -> list[Span]:
        """Merge; ask the model again about words left over by the merge and values whose label failed its check; merge once more."""
        kept, leftovers, rejected = await asyncio.to_thread(merge, spans, self._entities, text, self._window)
        if leftovers or rejected:
            extra = await self._model.ask_again(text, leftovers + rejected, asked)
            extra = [x for x in extra if not any(a <= x.start and x.end <= b and x.entity_id == e for a, b, e in rejected)]
            kept, _, again = await asyncio.to_thread(merge, kept + extra, self._entities, text, self._window)
            kept = sorted(kept + self._fallback(text, kept, rejected + again), key=lambda s: s.start)
        kept = [t for s in self._one_line(kept) if (t := self._tidy(s))]
        return await asyncio.to_thread(add_repeats, text, kept, self._config.service.repeat_min_chars)

    def _fallback(self, text: str, kept: list[Span], rejected: list[tuple[int, int, str]]) -> list[Span]:
        """A value whose label failed its check and that got no other label is masked as the fallback kind, never left visible."""
        gaps: list[tuple[int, int]] = []
        for a, b in sorted({(a, b) for a, b, _ in rejected if not any(k.start < b and a < k.end for k in kept)}):
            if gaps and a <= gaps[-1][1]:
                gaps[-1] = (gaps[-1][0], max(gaps[-1][1], b))
            else:
                gaps.append((a, b))
        return [Span(a, b, text[a:b], self._config.fallback_entity.id, 0.0, "ner") for a, b in gaps]

    def _one_line(self, spans: list[Span]) -> list[Span]:
        """Cut values that must not cross a line break."""
        out = []
        for s in spans:
            if "\n" in s.text and self._entities[s.entity_id].single_line:
                text = s.text[:s.text.index("\n")].rstrip()
                if len(text) < 2:
                    continue
                s = replace(s, text=text, end=s.start + len(text))
            out.append(s)
        return out

    def _tidy(self, s: Span) -> Span | None:
        """No space at the edges and no leading title ("Dr. "). A span is never emptied by the title rule."""
        text = s.text.strip()
        if not text:
            return None
        start = s.start + len(s.text) - len(s.text.lstrip())
        m = self._titles[s.entity_id].match(text) if s.entity_id in self._titles else None
        cut = m.end() if m and text[m.end():].strip() else 0
        return replace(s, text=text[cut:], start=start + cut, end=start + len(text))

    def _mask(self, raw: str, reading: Reading, spans: list[Span]) -> tuple[str, list[str], list[Span]]:
        """Replace the values in the original text. Same value and kind = same number; numbers follow the order in the text."""
        tokens: list[str] = []
        placed: list[Span] = []
        known: dict[tuple[str, str], str] = {}
        counts: dict[str, int] = {}
        out, last = [], 0
        for s in spans:
            a, b = reading.original_span(s.start, s.end)
            if not last <= a < b <= len(raw):
                raise MaskingFailed("self-check: overlapping or out-of-range span")
            e = self._entities[s.entity_id]
            key = (s.entity_id, s.text)
            if key not in known:
                group = e.counter_group or e.id
                counts[group] = counts.get(group, 0) + 1
                known[key] = f"{{{e.token}:{counts[group]}}}"
            tokens.append(known[key])
            out += [raw[last:a], known[key]]
            placed.append(replace(s, start=a, end=b, text=raw[a:b]))
            last = b
        return "".join(out) + raw[last:], tokens, placed

    def _self_check(self, raw: str, spans: list[Span], asked: frozenset[str]) -> None:
        """No value a regex can prove may be left in what stays visible; else the request fails."""
        visible = list(raw)
        for s in spans:
            visible[s.start:s.end] = " " * (s.end - s.start)
        visible = read("".join(visible)).text
        left, _, _ = merge(find_patterns(visible, self._config, asked), self._entities, visible, self._window)
        if left:
            log.error("self-check failed: %s", sorted({s.entity_id for s in left}))
            raise MaskingFailed("self-check: a proven value is still in the masked text")
