"""Training recipe: settings are data, the best checkpoint is chosen by F1, runs are recorded, production is protected.
Run: .venv/bin/python -m pytest tests/test_train_recipe.py -q"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
import train_recipe as T  # noqa: E402

RECIPE = ROOT / "train/configs/finetune.yaml"


def test_recipe_encodes_the_plan_for_every_hardware_choice():
    for hw in ("a100", "gpu24", "gpu24_small", "cpu_smoke"):
        r = T.load_recipe(RECIPE, hw)
        assert r["base_model"] == "nvidia/gliner-PII" and r["select_by"] == "f1"
        assert (r["lr"], r["others_lr"], r["epochs"], r["warmup_ratio"]) == (1e-5, 5e-5, 2, 0.1)
        assert r["max_types"] == 25 and r["max_neg_type_ratio"] == 1 and r["save_limit"] is None
        assert r["hardware"] == hw and r["batch_size"] >= 1 and r["grad_accum"] >= 1


def test_effective_batch_is_comparable_across_hardware():
    eff = {hw: T.load_recipe(RECIPE, hw)["batch_size"] * T.load_recipe(RECIPE, hw)["grad_accum"] for hw in ("a100", "gpu24", "gpu24_small")}
    assert eff["a100"] == eff["gpu24"] == eff["gpu24_small"] == 32      # same effective batch: results stay comparable across cards


@pytest.mark.parametrize("patch,msg", [({"lr": 0}, "lr"), ({"epochs": 0}, "epochs"), ({"select_by": "vibes"}, "select_by"),
                                       ({"max_types": 99}, "max_types"), ({"batch_size": 0}, "batch_size"), ({"base_model": ""}, "base_model")])
def test_bad_values_fail_fast(tmp_path, patch, msg):
    d = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    d["common"].update({k: v for k, v in patch.items() if k in d["common"]})
    d.update({k: v for k, v in patch.items() if k in d and k != "common"})
    d["hardware"]["a100"].update({k: v for k, v in patch.items() if k == "batch_size"})
    if "max_types" in patch:
        d["label_sampling"]["max_types"] = patch["max_types"]
    p = tmp_path / "r.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(T.RecipeError, match=msg):
        T.load_recipe(p, "a100")


def test_unknown_hardware_is_rejected():
    with pytest.raises(T.RecipeError, match="hardware"):
        T.load_recipe(RECIPE, "tpu")


def test_training_kwargs_choose_by_f1_means_no_eval_loss_best_model_and_all_checkpoints_kept():
    r = T.load_recipe(RECIPE, "a100")
    k = T.training_kwargs(r, Path("/tmp/out"), steps_per_epoch=100, seed=7, use_cpu=False)
    assert k["learning_rate"] == 1e-5 and k["others_lr"] == 5e-5 and k["lr_scheduler_type"] == "cosine"
    assert k["load_best_model_at_end"] is False and "metric_for_best_model" not in k
    assert k["save_total_limit"] is None and k["save_strategy"] == "epoch" and k["seed"] == 7 and k["fp16"] is True
    r2 = dict(r, select_by="eval_loss")
    k2 = T.training_kwargs(r2, Path("/tmp/out"), steps_per_epoch=100, seed=7, use_cpu=False)
    assert k2["load_best_model_at_end"] is True and k2["metric_for_best_model"] == "eval_loss"
    assert T.training_kwargs(r, Path("/tmp/o"), 100, 1, use_cpu=True)["fp16"] is False


def test_pick_best_checkpoint_by_f1_with_a_deterministic_tie_rule():
    assert T.pick_best({"checkpoint-100": 0.80, "checkpoint-200": 0.86, "checkpoint-300": 0.84}) == "checkpoint-200"
    assert T.pick_best({"checkpoint-100": 0.86, "checkpoint-200": 0.86}) == "checkpoint-200"      # tie: later one, trained on more data
    with pytest.raises(T.RecipeError, match="no checkpoints"):
        T.pick_best({})


def test_output_folder_must_be_new_and_never_the_production_model(tmp_path):
    prod = tmp_path / "models" / "pii_gliner"
    prod.mkdir(parents=True)
    with pytest.raises(T.RecipeError, match="production"):
        T.check_out_dir(prod, production=prod)
    with pytest.raises(T.RecipeError, match="production"):
        T.check_out_dir(tmp_path / "models" / ".." / "models" / "pii_gliner", production=prod)
    used = tmp_path / "run1"
    used.mkdir()
    (used / "x.bin").write_text("x")
    with pytest.raises(T.RecipeError, match="not empty"):
        T.check_out_dir(used, production=prod)
    T.check_out_dir(tmp_path / "run2", production=prod)                    # new folder is fine
    empty = tmp_path / "empty"
    empty.mkdir()
    T.check_out_dir(empty, production=prod)                                 # empty existing folder is fine


def test_run_record_ties_the_model_to_its_data_code_settings_and_versions(tmp_path):
    data = tmp_path / "d"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"version": "dataset", "file_sha256": {"train_gliner.json": "abc"}}), encoding="utf-8")
    r = T.load_recipe(RECIPE, "a100")
    rec = T.build_run_record(r, data_dir=data, seed=5, versions={"gliner": "0.2.30", "torch": "2.x"}, code_state={"commit": "deadbeef", "dirty": ["train/x.py"]},
                             train_examples=10, dev_examples=2, elapsed_s=12.345, checkpoint_scores=None)
    assert rec["dataset"]["version"] == "dataset" and len(rec["dataset"]["manifest_sha256"]) == 64
    assert rec["recipe"]["lr"] == 1e-5 and rec["seed"] == 5 and rec["versions"]["gliner"] == "0.2.30"
    assert rec["code"]["commit"] == "deadbeef" and rec["train_examples"] == 10 and rec["elapsed_s"] == 12.3
    json.dumps(rec)                                                         # must be serialisable
    rec2 = T.build_run_record(r, data_dir=tmp_path / "missing", seed=1, versions={}, code_state={}, train_examples=1, dev_examples=1, elapsed_s=1, checkpoint_scores={"checkpoint-1": 0.5})
    assert rec2["dataset"]["manifest_sha256"] is None and rec2["checkpoint_f1"] == {"checkpoint-1": 0.5}


def test_label_sampling_is_applied_to_the_model_config():
    class Cfg:
        max_types, max_neg_type_ratio = 1, 5
    c = Cfg()
    T.apply_label_sampling(c, T.load_recipe(RECIPE, "a100"))
    assert (c.max_types, c.max_neg_type_ratio) == (25, 1)


def _run_dir(tmp_path, names=("checkpoint-100", "checkpoint-200", "checkpoint-300")):
    run = tmp_path / "run"
    for n in names:
        (run / n).mkdir(parents=True)
        (run / n / "pytorch_model.bin").write_text(n)
    (run / "training_summary.json").write_text(json.dumps({"run_record": {"checkpoint_f1": None}}))
    return run


def test_score_checkpoints_scores_every_checkpoint_and_records_the_choice(tmp_path):
    run = _run_dir(tmp_path)
    f1 = {"checkpoint-100": 0.70, "checkpoint-200": 0.82, "checkpoint-300": 0.80}
    best = T.select_and_record(run, lambda p: f1[p.name])
    assert best == "checkpoint-200"
    rec = json.loads((run / "training_summary.json").read_text())["run_record"]
    assert rec["checkpoint_f1"] == f1 and rec["best_checkpoint"] == "checkpoint-200"
    assert (run / "best" / "pytorch_model.bin").read_text() == "checkpoint-200"            # best copied to a stable folder name


def test_checkpoints_sort_numerically_not_alphabetically(tmp_path):
    run = _run_dir(tmp_path, ("checkpoint-90", "checkpoint-1000"))
    assert [p.name for p in T.list_checkpoints(run)] == ["checkpoint-90", "checkpoint-1000"]


def test_no_checkpoints_is_an_error_and_an_existing_best_folder_is_not_overwritten(tmp_path):
    with pytest.raises(T.RecipeError, match="no checkpoints"):
        T.select_and_record(tmp_path, lambda p: 0.0)
    run = _run_dir(tmp_path / "x")
    (run / "best").mkdir()
    with pytest.raises(T.RecipeError, match="best"):
        T.select_and_record(run, lambda p: 0.5)


def test_explicit_base_model_wins_over_the_recipe_and_the_default_defers_to_it():
    r = {"base_model": "nvidia/gliner-PII"}
    assert T.resolve_base_model("/pod/models/nvidia_gliner_pii", "urchade/gliner_large-v2.1", r) == "/pod/models/nvidia_gliner_pii"
    assert T.resolve_base_model("urchade/gliner_large-v2.1", "urchade/gliner_large-v2.1", r) == "nvidia/gliner-PII"


def test_the_exam_asks_every_kind_and_uses_only_fully_labelled_rows():
    kinds = ["email", "name", "ssn"]
    rows = [{"source": s} for s in ("single", "single", "longdoc", "single")]
    records = [{"tokenized_text": ["a"], "ner": [[0, 0, n]], "ner_negatives": ["ssn"]} for n in ("email", "name", "email", "their own name")]
    got = T.exam_rows(records, rows, ["single"], kinds, most=10, seed=1)
    assert sorted(g["ner"][0][2] for g in got) == ["email", "name"]       # an incomplete source and a kind the service never asks are left out
    assert all("ner_negatives" not in g for g in got)
    assert len(T.exam_rows(records, rows, ["single"], kinds, most=1, seed=1)) == 1
    with pytest.raises(T.RecipeError, match="no dev rows"):
        T.exam_rows(records, rows, ["other"], kinds, most=10, seed=1)
    with pytest.raises(T.RecipeError, match="do not match"):
        T.exam_rows(records[:2], rows, ["single"], kinds, most=10, seed=1)


def test_the_epoch_exam_does_not_need_the_dataset_builder():
    code = "import sys; sys.path.insert(0, 'train'); import select_checkpoint as S; assert 'generate_data' not in sys.modules; print(*S.exam_settings()[:2]); print(len(S.exam_settings()[2]))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr            # a training machine has only train/requirements-train.txt
    entities = yaml.safe_load((ROOT / "entities_config.yaml").read_text())["entities"]
    assert out.stdout.split()[0] == "0.3" and int(out.stdout.split()[-1]) == len({e["gliner_label"] for e in entities if e.get("enabled", True)})
