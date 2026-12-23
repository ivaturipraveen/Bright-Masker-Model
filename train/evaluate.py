"""Accuracy of the running configuration (model + regexes + merge) on a labelled test set.

    python train/evaluate.py tests/fixtures/validation_v1.jsonl [--limit N] [--json report.json]

One JSON object per line: {"text": ..., "spans": [{"start", "end", "ids": [entity ids that are right]}], "ignore": [{"start", "end"}]}.
MODEL=urchade measures the other model. Never tune on the file you report on.

  label   right entity on overlapping text        masked   any mask covers the whole value (what a leak is measured by)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masker.config import load_config  # noqa: E402
from masker.model import Model  # noqa: E402
from masker.pipeline import Pipeline  # noqa: E402


def score(rows: list[dict], results: list[list[tuple[int, int, str]]]) -> dict:
    """`results[i]` holds the (start, end, entity id) found in rows[i]."""
    tp, fn, fp, masked, total = Counter(), Counter(), Counter(), 0, 0
    for row, found in zip(rows, results, strict=True):
        free = list(found)
        for gold in row["spans"]:
            a, b, ids = gold["start"], gold["end"], gold["ids"]
            total += 1
            covered = {i for s, e, _ in found for i in range(max(s, a), min(e, b))}
            masked += all(i in covered or not row["text"][i].isalnum() for i in range(a, b))
            hit = next((f for f in free if f[2] in ids and f[0] < b and a < f[1]), None)
            if hit:
                free.remove(hit)
                tp[hit[2]] += 1
            else:
                fn[ids[0]] += 1
        for s, e, i in free:
            if not any(s < g["end"] and g["start"] < e for g in row.get("ignore", [])):
                fp[i] += 1

    def prf(t: int, f: int, n: int) -> dict:
        p, r = t / (t + f) if t + f else 0.0, t / (t + n) if t + n else 0.0
        return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "tp": t, "fp": f, "fn": n}

    return {"rows": len(rows), "label": prf(tp.total(), fp.total(), fn.total()), "masked": round(masked / total, 3) if total else None,
            "entities": {i: prf(tp[i], fp[i], fn[i]) for i in sorted(tp | fp | fn)}}


async def run(rows: list[dict]) -> tuple[str, list]:
    config = load_config()
    pipeline = Pipeline(config, Model(config))
    results = []
    for row in rows:
        results.append([(s.start, s.end, s.entity_id) for s in (await pipeline.process(row["text"])).spans])
    return config.model.display_name, results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
    model, results = asyncio.run(run(rows))
    report = {"model": model, "data": str(args.data), **score(rows, results)}
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, m in report["entities"].items():
        print(f"{name:34} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  (tp {m['tp']}, fp {m['fp']}, fn {m['fn']})")
    print(f"\n{model}, {report['rows']} rows: {report['label']}  values fully masked: {report['masked']}")


if __name__ == "__main__":
    main()
