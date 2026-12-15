"""Pick the best epoch of a fine-tuning run by dev-set F1 (not eval loss; BM-060).

  python train/select_checkpoint.py --run models/finetune_runs/<run> --dev train/data/train_v3/dev_gliner.json [--threshold 0.5]

Scores every checkpoint-* folder with GLiNER's own evaluate(), copies the best to <run>/best and records all scores in training_summary.json.
Needs gliner (GPU recommended). The selection logic itself is in train_recipe.py and is unit-tested."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import train_recipe as T  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True, help="dev_gliner.json built with the training data")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import random
    import torch
    random.seed(a.seed)                  # evaluate() shuffles label order: fixed seed so two scorings of one checkpoint agree
    torch.manual_seed(a.seed)
    from gliner import GLiNER
    dev = json.loads(a.dev.read_text(encoding="utf-8"))

    def scorer(path: Path) -> float:
        model = GLiNER.from_pretrained(str(path))
        model.to("cuda" if __import__("torch").cuda.is_available() else "cpu")
        _, f1 = model.evaluate(dev, flat_ner=True, threshold=a.threshold, batch_size=a.batch_size)
        print(f"  {path.name}: F1 {f1:.4f}", flush=True)
        return f1
    try:
        best = T.select_and_record(a.run, scorer)
    except T.RecipeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(f"best checkpoint: {best} (copied to {a.run / 'best'})")


if __name__ == "__main__":
    main()
