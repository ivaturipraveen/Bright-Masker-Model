"""Fine-tune the GLiNER model on a dataset of build_dataset.py. Every training setting comes from the recipe (train/configs/finetune.yaml).

    python train/finetune.py --data <build>/train_gliner.json --dev-data <build>/dev_gliner.json --hardware a100 --out models/runs/<new folder>

Needs a CUDA GPU. Every epoch is kept; pick the best one afterwards with select_checkpoint.py."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import train_recipe as recipe_lib      # pure helpers: recipe, trainer kwargs, run record (tested)
DEFAULT_RECIPE = ROOT / "train" / "configs" / "finetune.yaml"


def load_data(train_path: Path, dev_path: Path) -> tuple[list[dict], list[dict]]:
    """The dev file is used as given: the builder holds out whole templates for it, a random split would leak them."""
    return json.loads(Path(train_path).read_text(encoding="utf-8")), json.loads(Path(dev_path).read_text(encoding="utf-8"))


def copy_data_manifest(data_path: Path, out_dir: Path) -> None:
    """Keep the dataset manifest next to the model so a model can be traced to its exact training data."""
    manifest = Path(data_path).parent / "manifest.json"
    if manifest.exists():
        shutil.copy(manifest, Path(out_dir) / "training_data_manifest.json")


def _fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f}min"


def _lib_versions() -> dict:
    from importlib import metadata
    out = {"python": sys.version.split()[0]}
    for pkg in ("gliner", "torch", "transformers", "accelerate"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _code_state() -> dict:
    import subprocess

    def git(*a: str) -> str:
        try:
            return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    return {"commit": git("rev-parse", "HEAD"), "dirty": git("status", "--short", "--", "train", "config.yaml").splitlines()}


def run_training(data_path: Path, dev_data: Path, base_model: str, out_dir: Path, recipe: dict, seed: int, use_cpu: bool) -> None:
    try:
        from gliner import GLiNER
        from gliner.training import Trainer, TrainingArguments
        from gliner.data_processing import UniEncoderSpanDataCollator, UniEncoderTokenDataCollator
        from gliner.data_processing.processor import UniEncoderSpanProcessor, UniEncoderTokenProcessor
    except ImportError:
        print("\nERROR: gliner not installed. Run:\n  pip install gliner torch transformers", file=sys.stderr)
        sys.exit(1)

    # ── Load data ────────────────────────────────────────────────────────────
    print(f"\nLoading training data from {data_path}…")
    train_data, val_data = load_data(data_path, dev_data)
    print(f"  Train : {len(train_data):,} examples")
    print(f"  Val   : {len(val_data):,} examples")

    # ── Count entity coverage ────────────────────────────────────────────────
    entity_counts: dict[str, int] = {}
    for ex in train_data:
        for span in ex.get("ner", []):
            lbl = span[2] if len(span) > 2 else "?"
            entity_counts[lbl] = entity_counts.get(lbl, 0) + 1
    print(f"  Entity types in train : {len(entity_counts)}")

    # ── Load model ───────────────────────────────────────────────────────────
    print(f"\nLoading base model: {base_model}")
    t_load = time.perf_counter()
    model = GLiNER.from_pretrained(base_model)
    print(f"  Model loaded in {_fmt_time(time.perf_counter() - t_load)}")
    recipe_lib.apply_label_sampling(model.config, recipe)       # explicit, not library defaults

    # ── Compute steps ────────────────────────────────────────────────────────
    steps_per_epoch = math.ceil(len(train_data) / (recipe["batch_size"] * recipe["grad_accum"]))
    total_steps = steps_per_epoch * recipe["epochs"]
    warmup_steps = int(total_steps * recipe["warmup_ratio"])

    print(f"\nTraining settings ({recipe['hardware']}):")
    print(f"  Epochs          : {recipe['epochs']}")
    print(f"  Batch size      : {recipe['batch_size']}  (grad accum x{recipe['grad_accum']})")
    print(f"  Effective batch : {recipe['batch_size'] * recipe['grad_accum']}")
    print(f"  Learning rate   : {recipe['lr']}")
    print(f"  Total steps     : {total_steps:,}  (warmup {warmup_steps})")
    print(f"  Mixed precision : {'yes' if recipe['fp16'] else 'no'}")

    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(**recipe_lib.training_kwargs(recipe, out_dir, steps_per_epoch, seed, use_cpu))

    # ── Build GLiNER-native data collator ────────────────────────────────────
    tokenizer    = model.data_processor.transformer_tokenizer
    words_split  = model.data_processor.words_splitter
    model_type   = getattr(model.config, "model_type", "gliner_uni_encoder_span")

    if "token" in model_type:
        processor = UniEncoderTokenProcessor(model.config, tokenizer, words_split)
        collator  = UniEncoderTokenDataCollator(model.config, data_processor=processor)
    else:
        processor = UniEncoderSpanProcessor(model.config, tokenizer, words_split)
        collator  = UniEncoderSpanDataCollator(model.config, data_processor=processor)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=collator,
    )

    print(f"\nFine-tuning started…")
    t_train = time.perf_counter()

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted — saving current state…")

    elapsed = time.perf_counter() - t_train
    print(f"\nTraining complete in {_fmt_time(elapsed)}")

    # ── Save final model ─────────────────────────────────────────────────────
    model.save_pretrained(str(out_dir))
    copy_data_manifest(data_path, out_dir)
    print(f"Model saved to: {out_dir}")

    # ── Write training summary ────────────────────────────────────────────────
    summary = {
        "base_model": base_model,
        "epochs": recipe["epochs"],
        "train_examples": len(train_data),
        "dev_examples": len(val_data),
        "entity_types": len(entity_counts),
        "elapsed_s": round(elapsed, 1),
        # recipe, dataset identity, code state and versions: a model can be traced to exactly what made it
        "run_record": recipe_lib.build_run_record(recipe, data_path.parent, seed, _lib_versions(), _code_state(), len(train_data), len(val_data), elapsed, None),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nNext, pick the best epoch by F1:  python train/select_checkpoint.py --run {out_dir} --dev {dev_data}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="train_gliner.json of a dataset build")
    parser.add_argument("--dev-data", type=Path, required=True, help="dev_gliner.json of the same build")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for this run")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--hardware", default="a100", help="hardware choice inside the recipe (a100, gpu24, gpu24_small, cpu_smoke)")
    parser.add_argument("--base-model", default=None, help="continue from this checkpoint instead of the recipe's base model")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        recipe = recipe_lib.load_recipe(args.recipe, args.hardware)
        recipe_lib.check_out_dir(args.out, served=[ROOT / m["path"] for m in yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["models"].values()])
    except recipe_lib.RecipeError as exc:
        sys.exit(f"ERROR: {exc}")
    run_training(args.data, args.dev_data, args.base_model or recipe["base_model"], args.out, recipe, args.seed, use_cpu=args.hardware == "cpu_smoke")


if __name__ == "__main__":
    main()
