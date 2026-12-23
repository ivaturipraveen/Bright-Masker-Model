"""One name scheme for the training data: a person's name is tagged as `first_name` + `last_name` spans, except a fixed share of rows
(`keep_whole_fraction`, chosen by row id) where the whole name stays ONE `person_name` span. The model learns both labels; the service asks
for one of them per request, and the trainer never uses one as a negative of the other (training_negatives.conflict_groups). Rule lists (prefixes, suffixes) are data in the recipe
(`name_scheme:` block), not code. Complexity O(total span characters); spans stay inside the original text and never overlap."""
from __future__ import annotations

import hashlib
import re

_TOKEN = re.compile(r"\S+")


def _split(text: str, start: int, end: int, cfg: dict) -> list[tuple[int, int, str]] | None:
    """None = the split is ambiguous and the config asks to drop such rows (Korean 'Kim Min Soo': family name first; compound given names)."""
    prefixes = {t.lower() for t in cfg.get("prefix_tokens", [])}
    suffixes = {t.lower() for t in cfg.get("suffix_tokens", [])}
    attach = {t.lower() for t in cfg.get("attach_suffix_tokens", [])}
    toks = [(start + m.start(), start + m.end(), m.group().rstrip(",;").lower()) for m in _TOKEN.finditer(text[start:end])]
    while toks and toks[0][2] in prefixes:
        toks.pop(0)                                         # "W/o", "Dr.": not part of the name value
    while toks and toks[-1][2] in suffixes:
        toks.pop()                                          # "Esq.", "PhD": not part of the name value
    if not toks:
        return []
    if len(toks) == 1:
        return [(toks[0][0], toks[0][1], cfg["single_token_label"])]
    last = len(toks) - 1
    core = [t for t in toks if t[2] not in attach]
    if cfg.get("drop_ambiguous_three_token_names") and len(core) == 3 and not any(t[2].endswith(".") or len(t[2]) == 1 for t in core):
        return None                                         # an initial ("K.") marks the middle name, so only initial-free triples are ambiguous
    while last > 1 and toks[last][2] in attach:             # "Smith Jr.": the generational suffix stays with the last name
        last -= 1
    return [(toks[0][0], toks[last - 1][1], "first_name"), (toks[last][0], toks[-1][1], "last_name")]


def _keeps_whole(row: dict, fraction: float) -> bool:
    if fraction <= 0:
        return False
    h = int(hashlib.sha256(("whole:" + str(row.get("id", row["text"]))).encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)
    return h < fraction


def _whole(text: str, start: int, end: int, label: str, cfg: dict) -> list[tuple[int, int, str]]:
    """The full name as one span, without its title or degree ("Dr.", "PhD" are not part of the value)."""
    parts = _split(text, start, end, {**cfg, "drop_ambiguous_three_token_names": False})
    return [(parts[0][0], parts[-1][1], label)] if parts else []


def _as_whole_names(text: str, spans: list, label: str) -> list:
    """Every name span takes the whole-name label; a first_name directly followed (only spaces between) by a last_name is one span.
    A lone "Olivia" is included: a request for persons must find it too. O(n log n)."""
    out, prev = [], None
    for s, e, i in sorted(spans):
        if prev == "first_name" and i == "last_name" and text[out[-1][1]:s].strip(" ") == "":
            out[-1] = (out[-1][0], e, label)
        else:
            out.append((s, e, label if i in ("first_name", "last_name") else i))
        prev = i
    return out


def apply_name_scheme(rows: list[dict], cfg: dict | None) -> list[dict]:
    """Split every span of a retired label (default `person_name`) into first/last spans. In the `keep_whole_fraction` share of rows the
    opposite: every name, full or alone, carries that label, and a first_name directly followed by a last_name is one span."""
    if not cfg:
        return rows
    retire = set(cfg.get("retire", []))
    keep = float(cfg.get("keep_whole_fraction", 0.0))
    out = []
    for r in rows:
        if _keeps_whole(r, keep):
            joined = _as_whole_names(r["text"], r["spans"], sorted(retire)[0])
            out.append({**r, "spans": sorted(p for s, e, i in joined for p in (_whole(r["text"], s, e, i, cfg) if i in retire else [(s, e, i)]))})
            continue
        if not any(i in retire for _, _, i in r["spans"]):
            out.append(r)
            continue
        spans, drop = [], False
        for s, e, i in r["spans"]:
            part = _split(r["text"], s, e, cfg) if i in retire else [(s, e, i)]
            if part is None:                                # leaving the name untagged would teach "this name is not PII": drop the whole row
                drop = True
                break
            spans.extend(part)
        if not drop:
            out.append({**r, "spans": sorted(spans)})
    return out
