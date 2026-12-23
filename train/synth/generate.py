"""Generate a synthetic PII/PHI dataset (no real data).
    python train/synth/generate.py --seed 7 --rows-per-entity 40 --out DIR [--entities a,b]
Writes DIR/synth.jsonl (builder row format + meta) and DIR/manifest.json (seed, git commit, config hashes, limits, stats). DIR must be new or empty
(datasets are immutable). Run train/synth/preflight.py on DIR before anything is trained on it."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rows-per-entity", type=int, required=True,
                    help="target passages per entity (contrast sets and negatives are added on top, then passages are packed into rows)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--entities", help="comma list; default = every entity that has frames written")
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        print(f"{a.out} is not empty: datasets are immutable, use a new directory", file=sys.stderr)
        return 2
    cat = engine.load_catalog()
    limits = engine.resolve_limits(cat)
    eng = engine.SynthEngine(a.seed, limits[:2], entities=a.entities.split(",") if a.entities else None)
    rows, stats = eng.generate(a.rows_per_entity)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "synth.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    manifest = {"version": "synth", "built_on": date.today().isoformat(), "seed": a.seed, "rows_per_entity": a.rows_per_entity, "rows": len(rows),
                "reference_date": str(eng.ref), "model_limits": {"max_len": limits[0], "max_width": limits[1], "source": limits[2]},
                "masker_repo_commit": engine.git_head(), "stats": stats,
                "config_sha256": {str(f.relative_to(engine.DATA)): _sha(f) for f in sorted(engine.DATA.rglob("*.yaml"))},
                "inputs_sha256": {"config.yaml": _sha(engine.ROOT / cat["engine"]["entities_yaml"]),
                                  "new_entities.yaml": _sha(engine.ROOT / cat["engine"]["registry_yaml"])},
                "file_sha256": {"synth.jsonl": _sha(a.out / "synth.jsonl")}}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {a.out}; stats {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
