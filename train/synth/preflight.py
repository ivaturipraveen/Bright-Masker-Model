"""Pre-flight gate for a generated synthetic dataset. Exit code 1 unless every check passes.
    python train/synth/preflight.py --data DIR_OR_JSONL [--json report.json] [--set min_rows=20 ...] [--entities a,b,c]

Checks (thresholds: data/gate.yaml): span text == text[start:end] and no padding; no overlap; no row over max_len / span wider than max_width (limits come from
the model config through the dataset builder); per entity: rows, distinct frames, distinct cues, value variety, label balance; collisions (same surface, same
line context, two labels); contrast groups really share value shapes across labels; negatives exist. Complexity: O(total spans) plus one tokenization per row."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402

_SHAPE = re.compile(r"[A-Za-z0-9]")


def shape(v: str) -> str:
    """Value shape: digits -> 0, upper -> A, lower -> a, other characters kept, repeats collapsed to the run length cap."""
    return "".join("0" if c.isdigit() else "A" if c.isupper() else "a" if c.isalpha() else c for c in v)


def load_rows(path: Path) -> list[dict]:
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no .jsonl file in {p}")
    return [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_gate(path: Path = engine.DATA / "gate.yaml", overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.update(overrides or {})
    return cfg


def _cleaner():
    """The builder's production cleaning (train/dataset/text_cleaning.py); rows are checked again after it runs."""
    d = str(engine.ROOT / "train" / "dataset")
    if d not in sys.path:
        sys.path.insert(0, d)
    from text_cleaning import clean_row
    return clean_row


def _shared_cue_errors(cat: dict, err) -> None:
    """One keyword phrase must not point at two entity ids: the model cannot learn a label from an ambiguous cue."""
    by: dict[str, set[str]] = defaultdict(set)
    for eid, spec in cat["entities"].items():
        for cue in spec.get("cues") or []:
            by[re.sub(r"\s+", " ", str(cue).strip().lower())].add(eid)
    for cue, ids in sorted(by.items()):
        if len(ids) > 1:
            err("shared_cue", f"cue phrase {cue!r} is used by {sorted(ids)}")


def check(rows: list[dict], cfg: dict, required: list[str], limits: tuple[int, int], groups: list[dict] | None = None, core=None) -> dict:
    """-> {"errors": [{check, entity, detail}], "entities": {eid: metrics}, "groups": {...}, "totals": {...}}."""
    core = core or engine._core()
    max_len, max_width = limits
    errors: list[dict] = []

    def err(check_: str, detail: str, entity: str = "") -> None:
        errors.append({"check": check_, "entity": entity, "detail": detail})

    rows_with: Counter = Counter()
    spans_of: Counter = Counter()
    values: defaultdict = defaultdict(set)
    frames: defaultdict = defaultdict(set)
    cues: defaultdict = defaultdict(set)
    ctx: defaultdict = defaultdict(set)                     # (left, surface, right) -> entity ids
    ctx_example: dict = {}
    shapes_by_ent: defaultdict = defaultdict(set)
    n_neg_rows = n_over = n_bad = 0
    cap = cfg["collision_context_chars"]
    clean_row = _cleaner()
    _shared_cue_errors(engine.load_catalog(), err)
    for r in rows:
        text, spans = r["text"], sorted(r["spans"])
        meta = r.get("meta", {})
        texts = meta.get("span_text")
        prev = -1
        for k, (s, e, i) in enumerate(r["spans"]):                 # stored order: span_text is parallel to it
            if texts is not None and 0 <= s < e <= len(text) and texts[k] != text[s:e]:
                err("span_text", f"{r['id']}: stored span text {texts[k]!r} != text[{s}:{e}] {text[s:e]!r} (offset drift)", i)
                n_bad += 1
        for k, (s, e, i) in enumerate(spans):
            if not (0 <= s < e <= len(text)):
                err("span_offsets", f"{r['id']}: span {s}:{e} outside the text", i)
                n_bad += 1
                continue
            if text[s:e] != text[s:e].strip():
                err("span_padded", f"{r['id']}: span {text[s:e]!r} has leading/trailing whitespace", i)
            if s < prev:
                err("overlap", f"{r['id']}: span {s}:{e} overlaps the previous span", i)
                n_bad += 1
            prev = max(prev, e)
            v = text[s:e]
            spans_of[i] += 1
            values[i].add(v)
            shapes_by_ent[i].add(shape(v))
            ls = text.rfind("\n", 0, s) + 1                          # context = up to `collision_context_lines` previous lines (table / CSV header) + this line up to the value
            for _ in range(cfg["collision_context_lines"]):
                ls = text.rfind("\n", 0, max(ls - 1, 0)) + 1 if ls else 0
            ls = max(ls, s - 3 * cap)
            le = e + cap if text.find("\n", e) < 0 else min(text.find("\n", e), e + cap)
            key = (text[ls:s], v, text[e:le])
            ctx[key].add(i)
            ctx_example.setdefault(key, r["id"])
        for i in {i for _, _, i in spans}:
            rows_with[i] += 1
        for u in meta.get("units", []):
            frames[u[0]].add(u[1])
            cues[u[0]].add(u[2])
        if meta.get("negative_passages"):
            n_neg_rows += 1
        try:
            g = core.to_gliner(text, [tuple(s) for s in spans])
            if len(g["tokenized_text"]) > max_len:
                err("max_len", f"{r['id']}: {len(g['tokenized_text'])} tokens > {max_len}")
                n_over += 1
            if any(b - a + 1 > max_width for a, b, _ in g["ner"]):
                err("max_width", f"{r['id']}: a span is wider than {max_width} tokens")
        except core.SpanAlignmentError as ex:
            err("alignment", f"{r['id']}: {ex}")
            n_bad += 1
        if all(0 <= s < e <= len(text) for s, e, _ in spans):       # builder runs production cleaning before its gates: check the text the model will see
            try:
                cleaned = clean_row(text, [(s, e, i) for s, e, i in spans])
            except Exception as ex:                                # noqa: BLE001 - a cleaner crash on generated text is a gate failure, not a test crash
                err("cleaning", f"{r['id']}: cleaner raised {type(ex).__name__}: {ex}")
                cleaned = None
                n_bad += 1
            else:
                if cleaned is None:
                    err("cleaning", f"{r['id']}: production cleaning changed or removed a tagged value")
                    n_bad += 1
                else:
                    ctext, cspans = cleaned
                    if ctext != text:
                        try:
                            cg = core.to_gliner(ctext, [tuple(s) for s in cspans])
                            if len(cg["tokenized_text"]) > max_len:
                                err("cleaned_max_len", f"{r['id']}: cleaned row has {len(cg['tokenized_text'])} tokens > {max_len}")
                                n_over += 1
                            if any(b - a + 1 > max_width for a, b, _ in cg["ner"]):
                                err("cleaned_max_width", f"{r['id']}: a span is wider than {max_width} tokens after cleaning")
                        except core.SpanAlignmentError as ex:
                            err("cleaned_alignment", f"{r['id']}: {ex}")
                            n_bad += 1
    for key, ids in ctx.items():
        if len(ids) > 1:
            err("collision", f"{key[1]!r} labelled {sorted(ids)} in the same context {key[0][-30:]!r}_{key[2][:30]!r} (row {ctx_example[key]})", ",".join(sorted(ids)))

    med = statistics.median([spans_of[e] for e in required]) if required else 0
    table = {}
    for e in required:
        n, d = spans_of[e], len(values[e])
        floor = min(cfg["value_variety"]["ratio"] * n, cfg["value_variety"]["cap"])
        m = {"rows": rows_with[e], "spans": n, "distinct_frames": len(frames[e]), "distinct_cues": len(cues[e]), "distinct_values": d,
             "value_variety": round(d / n, 3) if n else 0.0, "balance": round(n / med, 2) if med else 0.0}
        table[e] = m
        if rows_with[e] < cfg["min_rows"]:
            err("min_rows", f"{rows_with[e]} < {cfg['min_rows']}", e)
        if len(frames[e]) < cfg["min_distinct_frames"]:
            err("min_distinct_frames", f"{len(frames[e])} < {cfg['min_distinct_frames']}", e)
        if len(cues[e]) < cfg["min_distinct_cues"]:
            err("min_distinct_cues", f"{len(cues[e])} < {cfg['min_distinct_cues']}", e)
        if d < floor and e not in cfg["closed_vocabulary"]:
            err("value_variety", f"{d} distinct values in {n} spans < {floor:.0f}", e)
        if med and not cfg["balance"]["min_ratio"] <= n / med <= cfg["balance"]["max_ratio"]:
            err("balance", f"{n} spans = {n / med:.2f} x the median ({med:.0f}); allowed {cfg['balance']['min_ratio']}..{cfg['balance']['max_ratio']}", e)

    gtab = {}
    for g in groups or []:
        mem = [m for m in g["members"] if m in table]
        if len(mem) < 2:
            continue
        shared = {s for a in mem for s in shapes_by_ent[a] if sum(s in shapes_by_ent[b] for b in mem) >= 2}
        surf = [v for v in set().union(*(values[m] for m in mem)) if sum(v in values[m] for m in mem) >= 2]
        gtab[g["id"]] = {"members": len(mem), "shared_shapes": len(shared), "shared_surfaces": len(surf)}
        if len(shared) < cfg["min_group_shared_shapes"]:
            err("contrast_group", f"group {g['id']}: {len(shared)} value shapes shared by two members < {cfg['min_group_shared_shapes']}", g["id"])
    if rows and n_neg_rows / len(rows) < cfg["min_negative_share"]:
        err("negatives", f"{n_neg_rows}/{len(rows)} rows carry an untagged look-alike < {cfg['min_negative_share']}")
    return {"errors": errors, "entities": table, "groups": gtab,
            "totals": {"rows": len(rows), "spans": sum(spans_of.values()), "negative_rows": n_neg_rows, "median_spans_per_entity": med}}


def render(report: dict) -> str:
    cols = ("rows", "spans", "distinct_frames", "distinct_cues", "distinct_values", "value_variety", "balance")
    bad = {e["entity"] for e in report["errors"] if e["entity"]}
    out = [f"{'entity':34}" + "".join(f"{c[:14]:>15}" for c in cols) + "  status"]
    for e, m in sorted(report["entities"].items()):
        out.append(f"{e:34}" + "".join(f"{m[c]:>15}" for c in cols) + ("  FAIL" if e in bad else "  ok"))
    out.append("")
    out.append("contrast groups (members present, value shapes shared by two members, surface strings shared): " +
               "; ".join(f"{k}: {v['members']}/{v['shared_shapes']}/{v['shared_surfaces']}" for k, v in report["groups"].items()))
    by = Counter(e["check"] for e in report["errors"])
    out.append(f"totals: {report['totals']}")
    out.append("ERRORS by check: " + (", ".join(f"{k}={v}" for k, v in sorted(by.items())) if by else "none"))
    for e in report["errors"][:40]:
        out.append(f"  [{e['check']}] {e['entity']}: {e['detail']}")
    if len(report["errors"]) > 40:
        out.append(f"  ... {len(report['errors']) - 40} more (see the JSON report)")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--set", action="append", default=[], help="gate key=value override, e.g. min_rows=20")
    ap.add_argument("--entities", help="comma list; default = the entity universe (production yaml + registry - retired)")
    a = ap.parse_args(argv)
    cat = engine.load_catalog()
    cfg = load_gate(overrides={k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)})
    required = a.entities.split(",") if a.entities else engine.entity_universe(cat)
    max_len, max_width, src = engine.resolve_limits(cat)
    rows = load_rows(a.data)
    rep = check(rows, cfg, required, (max_len, max_width), cat["contrast"]["groups"])
    rep["limits"] = {"max_len": max_len, "max_width": max_width, "source": src}
    print(render(rep))
    if a.json:
        a.json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
