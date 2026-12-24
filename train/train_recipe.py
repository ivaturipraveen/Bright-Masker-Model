"""Pure helpers for the fine-tuning recipe: load and validate settings, build trainer arguments, pick the best checkpoint
by F1, protect the production model folder, and write a run record. No torch/gliner import, so it is unit-tested (tests/test_train_recipe.py)."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import yaml


class RecipeError(ValueError):
    pass


def load_recipe(path: Path, hardware: str) -> dict:
    """-> flat settings dict for one hardware choice; fails fast on missing or implausible values."""
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    hw = d.get("hardware", {})
    if hardware not in hw:
        raise RecipeError(f"unknown hardware {hardware!r}; choose one of {sorted(hw)}")
    r = {"base_model": d.get("base_model", ""), "select_by": d.get("select_by", ""), **d["label_sampling"], **d["common"], **hw[hardware], "hardware": hardware}
    checks = [("base_model", bool(r["base_model"])), ("select_by", r["select_by"] in ("f1", "eval_loss")), ("lr", r["lr"] > 0), ("others_lr", r["others_lr"] > 0),
              ("epochs", r["epochs"] >= 1), ("batch_size", r["batch_size"] >= 1), ("grad_accum", r["grad_accum"] >= 1),
              ("max_types", 1 <= r["max_types"] <= 25), ("max_neg_type_ratio", r["max_neg_type_ratio"] >= 0), ("warmup_ratio", 0 <= r["warmup_ratio"] < 1)]
    bad = [k for k, ok in checks if not ok]
    if bad:
        raise RecipeError(f"invalid recipe value(s): {bad}")
    return r


def training_kwargs(r: dict, out_dir: Path, steps_per_epoch: int, seed: int, use_cpu: bool) -> dict:
    """Keyword arguments for gliner.training.TrainingArguments. With select_by=f1 the trainer must not pick a checkpoint by eval loss."""
    k = dict(output_dir=str(out_dir), learning_rate=r["lr"], weight_decay=r["weight_decay"], others_lr=r["others_lr"], others_weight_decay=r["weight_decay"],
             lr_scheduler_type="cosine", warmup_ratio=r["warmup_ratio"], per_device_train_batch_size=r["batch_size"],
             per_device_eval_batch_size=r["batch_size"] * 2, gradient_accumulation_steps=r["grad_accum"], num_train_epochs=r["epochs"],
             eval_strategy=r["eval_strategy"], save_strategy=r["eval_strategy"], save_total_limit=r["save_limit"], save_only_model=True,
             fp16=bool(r["fp16"]) and not use_cpu, seed=seed, dataloader_num_workers=0, use_cpu=use_cpu, report_to="none",
             logging_steps=max(1, steps_per_epoch // 4), max_grad_norm=r["max_grad_norm"], load_best_model_at_end=r["select_by"] == "eval_loss")
    if r["select_by"] == "eval_loss":
        k.update(metric_for_best_model="eval_loss", greater_is_better=False)
    return k


def apply_label_sampling(model_config, r: dict) -> None:
    """Set GLiNER's label sampling explicitly so a run does not depend on library defaults."""
    model_config.max_types, model_config.max_neg_type_ratio = r["max_types"], r["max_neg_type_ratio"]


def pick_best(scores: dict[str, float]) -> str:
    """Checkpoint with the highest F1; a tie goes to the later checkpoint (name order), which has seen more data."""
    if not scores:
        raise RecipeError("no checkpoints to choose from")
    return max(sorted(scores), key=lambda c: (scores[c], c))


def exam_rows(records: list[dict], rows: list[dict], sources: list[str], kinds: list[str], most: int, seed: int) -> list[dict]:
    """Dev records for choosing the best epoch the way the service works, every kind asked at once: only fully labelled sources and only labels the service asks."""
    if len(records) != len(rows):
        raise RecipeError(f"dev records ({len(records)}) do not match the dev rows ({len(rows)})")
    ok = [{k: v for k, v in g.items() if k != "ner_negatives"} for g, r in zip(records, rows) if r["source"] in sources and {n for *_, n in g["ner"]} <= set(kinds)]
    if not ok:
        raise RecipeError("no dev rows from fully labelled sources")
    return random.Random(seed).sample(ok, min(most, len(ok)))


def check_out_dir(out: Path, production: Path) -> None:
    """A run writes to a new (or empty) folder, never over the production model or an earlier run."""
    out, production = Path(out).resolve(), Path(production).resolve()
    if out == production or production in out.parents:
        raise RecipeError(f"refusing to write into the production model folder {production}")
    if out.exists() and any(out.iterdir()):
        raise RecipeError(f"output folder {out} is not empty: use a new folder per run")


def build_run_record(r: dict, data_dir: Path, seed: int, versions: dict, code_state: dict, train_examples: int, dev_examples: int,
                     elapsed_s: float, checkpoint_scores: dict | None) -> dict:
    """Everything needed to reproduce or audit a run: recipe, dataset identity, code state, library versions, scores."""
    manifest = Path(data_dir) / "manifest.json"
    meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    return {"recipe": r, "seed": seed, "versions": versions, "code": code_state, "train_examples": train_examples, "dev_examples": dev_examples,
            "elapsed_s": round(elapsed_s, 1), "checkpoint_f1": checkpoint_scores,
            "dataset": {"version": meta.get("version"), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
                        "file_sha256": meta.get("file_sha256")}}


def list_checkpoints(run_dir: Path) -> list[Path]:
    """checkpoint-<step> folders of a run, in step order (numeric, so 90 comes before 1000)."""
    return sorted((p for p in Path(run_dir).glob("checkpoint-*") if p.is_dir()), key=lambda p: int(p.name.rsplit("-", 1)[1]))


def select_and_record(run_dir: Path, scorer) -> str:
    """Score every checkpoint with scorer(path) -> F1, copy the best one to <run>/best and write the scores into training_summary.json."""
    import shutil
    cks = list_checkpoints(run_dir)
    if not cks:
        raise RecipeError(f"no checkpoints found in {run_dir}")
    best_dir = Path(run_dir) / "best"
    if best_dir.exists():
        raise RecipeError(f"{best_dir} already exists: a run is selected once")
    scores = {p.name: float(scorer(p)) for p in cks}
    best = pick_best(scores)
    shutil.copytree(Path(run_dir) / best, best_dir)
    summary_path = Path(run_dir) / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.setdefault("run_record", {}).update(checkpoint_f1=scores, best_checkpoint=best)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return best


def resolve_base_model(cli_value: str, cli_default: str, recipe: dict) -> str:
    """An explicitly given --base-model (e.g. a local copy on the pod) wins; the recipe's model applies when the flag was left at its default."""
    return recipe["base_model"] if cli_value == cli_default else cli_value
