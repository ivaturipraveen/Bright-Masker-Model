"""External training sources mapped to our labels. Only licences confirmed on the source page are used (privy: MIT).
A row is kept only if every tagged value in it maps to one of our entities or is allowed untagged; a row with any other PII type is dropped,
because leaving real PII untagged would teach the model that it is not PII (same rule as the Nemotron step: `nemotron_untagged_ok`)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterator


def load_privy(path: Path, label_map: dict[str, str], untagged_ok: list[str], min_chars: int, max_chars: int,
               per_label_cap: int = 0, rng=None) -> Iterator[tuple[str, str, list[tuple[int, int, str]], str]]:
    """Yield (uid, text, spans[(start, end, our_id)], template_id). per_label_cap > 0 stops a label once that many rows carry it; rng shuffles first so the cap does not favour the file order."""
    taken: Counter = Counter()
    ok = set(untagged_ok)
    rows = list(enumerate(json.loads(Path(path).read_text(encoding="utf-8"))))
    if rng is not None:
        rng.shuffle(rows)
    for n, r in rows:
        text = r["full_text"]
        if not min_chars <= len(text) <= max_chars or text[:2] in ("b'", 'b"'):        # b'...' rows are bytes-repr artifacts, not text
            continue
        spans, good = [], True
        for d in r["spans"]:
            t, s, e = d["entity_type"], d["start_position"], d["end_position"]
            if t in ok:
                continue
            if t not in label_map or text[s:e] != d["entity_value"] or s >= e:
                good = False
                break
            spans.append((s, e, label_map[t]))
        if not good or not spans:
            continue
        labels = {i for _, _, i in spans}
        if per_label_cap and any(taken[i] >= per_label_cap for i in labels):
            continue
        taken.update(labels)
        yield f"privy-{n}", text, sorted(spans), str(r.get("template_id", ""))
