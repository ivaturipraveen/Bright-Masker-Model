"""Pick the best epoch of a fine-tuning run by dev-set F1 (not eval loss), asked the way the service asks: every kind at once, at the service's cut-off.

  python train/select_checkpoint.py --run models/finetune_runs/<run> --dev train/data/builds/current/dev_gliner.json

Scores every checkpoint-* folder with GLiNER's own evaluate(), copies the best to <run>/best and records all scores in training_summary.json.
Needs gliner (GPU recommended). The selection logic itself is in train_recipe.py and is unit-tested."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import yaml  # noqa: E402
import train_recipe as T  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def exam_settings() -> tuple[float, list[str], list[str]]:
    """(cut-off of the service, fully labelled sources, every kind the service asks), read from the files so a training machine does not need the dataset builder."""
    profiles, data, entities = (yaml.safe_load((ROOT / f).read_text(encoding="utf-8")) for f in ("model_profiles.yaml", "train/configs/dataset.yaml", "entities_config.yaml"))
    return profiles["profiles"][profiles["default_profile"]]["threshold"], data["negatives"]["fully_labelled"], list(dict.fromkeys(e["gliner_label"] for e in entities["entities"] if e.get("enabled", True)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True, help="dev_gliner.json built with the training data")
    ap.add_argument("--threshold", type=float, help="default: the cut-off of the default profile in model_profiles.yaml")
    ap.add_argument("--max-rows", type=int, default=2000, help="dev rows in the exam, a fixed random choice")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import random
    import torch
    random.seed(a.seed)                  # evaluate() shuffles label order: fixed seed so two scorings of one checkpoint agree
    torch.manual_seed(a.seed)
    from gliner import GLiNER
    threshold, sources, kinds = exam_settings()
    threshold = threshold if a.threshold is None else a.threshold
    rows = [json.loads(line) for line in a.dev.with_name(a.dev.name.replace("_gliner.json", ".jsonl")).open(encoding="utf-8")]
    dev = T.exam_rows(json.loads(a.dev.read_text(encoding="utf-8")), rows, sources, kinds, a.max_rows, a.seed)
    print(f"exam: {len(dev)} dev rows, {len(kinds)} kinds asked at once, cut-off {threshold}")

    def scorer(path: Path) -> float:
        model = GLiNER.from_pretrained(str(path))
        model.to("cuda" if __import__("torch").cuda.is_available() else "cpu")
        _, f1 = model.evaluate(dev, flat_ner=True, threshold=threshold, batch_size=a.batch_size, entity_types=kinds)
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
