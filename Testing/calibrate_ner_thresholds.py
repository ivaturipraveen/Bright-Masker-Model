"""Calibrate per-entity GLiNER thresholds -> ner_thresholds.json.
Run from the repo root:
  GLINER_DEVICE=cpu .venv/bin/python Testing/calibrate_ner_thresholds.py [--data JSONL] [--csv CSV] [--out FILE]
"""
import argparse, asyncio, csv, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PH = re.compile(r"\[([A-Z][A-Z /_\-&]*?) \d+\]")


def gold_spans(orig, exp):  # copied from masker-eval/score.py
    last, pat, labels = 0, "", []
    for m in PH.finditer(exp):
        pat += re.escape(exp[last:m.start()]) + "(.+?)"; labels.append(m.group(1)); last = m.end()
    pat += re.escape(exp[last:])
    m = re.fullmatch(pat, orig, re.S)
    return None if not m else [(m.start(i + 1), m.end(i + 1), labels[i]) for i in range(len(labels))]


def pick(preds, n_gold, floor, min_support, precision_target):
    """preds: [(score, is_tp)] for one entity; n_gold: gold spans containing it.
    Returns dict(threshold, contest, ...) or None (global threshold applies)."""
    if n_gold < min_support:
        return None
    grid = [round(floor + 0.05 * i, 2) for i in range(int((0.95 - floor) / 0.05 + 1e-9) + 1)]
    best, contest = None, None
    for t in grid:
        kept = [tp for s, tp in preds if s >= t]
        tp = sum(kept); fp = len(kept) - tp; fn = max(n_gold - tp, 0)
        p = tp / (tp + fp) if kept else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if best is None or f1 > best[0]:  # strict '>' keeps the lower t on ties
            best = (f1, t, p, r)
        if contest is None and tp > 0 and p >= precision_target:
            contest = t
    if best[0] == 0:
        return None
    out = {"threshold": best[1], "support": n_gold, "precision": round(best[2], 3),
           "recall": round(best[3], 3), "f1": round(best[0], 3)}
    if contest is not None:
        out["contest"] = contest
    return out


def ov(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "../../masker-eval/data/validation_v1.jsonl"))
    ap.add_argument("--csv")
    ap.add_argument("--out", default="ner_thresholds.json")
    ap.add_argument("--floor", type=float, default=0.10)
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--precision-target", type=float, default=0.90)
    a = ap.parse_args()

    from config import AppConfig, Config
    from pipeline.ner_layer import NerLayer
    from pipeline.span_merger import SpanMerger

    cfg = AppConfig(settings=Config(gliner_threshold=a.floor, ner_thresholds_path=""))
    layer = NerLayer(cfg); layer._load_model()
    merger = SpanMerger()

    rows = []  # (text, gold [(s,e,set(ids))], ignore [(s,e)])
    sources = []
    if a.data and Path(a.data).exists():
        sources.append(a.data)
        for l in open(a.data, encoding="utf-8"):
            r = json.loads(l)
            rows.append((r["text"], [(x["start"], x["end"], set(x["ids"])) for x in r["spans"]],
                         [(x["start"], x["end"]) for x in r["ignore"]]))
    if a.csv:
        print("WARNING: --csv calibration rows overlap the acceptance set; acceptance is no longer held-out.")
        sources.append(a.csv)
        lab2ids = {}
        for e in cfg.entities:
            lab = re.sub(r"\s*\{n\}\]?", "", e.masking.format).lstrip("[").strip()
            lab2ids.setdefault(lab, set()).add(e.id)
        for r in csv.DictReader(open(a.csv, encoding="utf-8-sig")):
            g = gold_spans(r["Original Query"], r["Expected Masked Response"])
            if g:
                rows.append((r["Original Query"], [(s, e, lab2ids.get(l, set())) for s, e, l in g], []))

    preds, ngold = {}, {}
    for text, gold, ign in rows:
        for s, e, ids in gold:
            for i in ids:
                ngold[i] = ngold.get(i, 0) + 1
        for p in merger._validate_and_clean(asyncio.run(layer.analyze(text)), text):
            ps = (p.start, p.end)
            hit = [g for g in gold if ov(ps, g)]
            if not hit and any(ov(ps, x) for x in ign):
                continue
            preds.setdefault(p.entity_id, []).append(
                (p.confidence, any(p.entity_id in g[2] for g in hit)))

    labels = {}
    for eid, n in ngold.items():
        r = pick(preds.get(eid, []), n, a.floor, a.min_support, a.precision_target)
        if r:
            labels[eid] = r
    out = {"generated_by": "Testing/calibrate_ner_thresholds.py", "model": Path(layer._model_name).name,
           "data": [Path(x).name for x in sources], "floor": a.floor, "global": Config().gliner_threshold,
           "min_support": a.min_support, "precision_target": a.precision_target, "labels": labels}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"wrote {a.out}: {len(labels)} labels from {len(rows)} rows")


if __name__ == "__main__":
    main()
