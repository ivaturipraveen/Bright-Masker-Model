"""train/finetune.py must be able to train on a separate, template-held-out dev file (BM-026) and keep the data manifest with the model."""
import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("finetune_script", Path(__file__).resolve().parent.parent / "train" / "finetune.py")
ft = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ft)          # module level is imports and constants only; gliner/torch load inside run_training


def _write(p, rows):
    p.write_text(json.dumps(rows), encoding="utf-8")
    return p


def _rows(prefix, n):
    return [{"tokenized_text": [f"{prefix}{i}"], "ner": []} for i in range(n)]


def test_default_split_is_unchanged_random_90_10(tmp_path):
    data = _write(tmp_path / "d.json", _rows("a", 100))
    train, dev = ft.load_data(data, seed=1)
    assert (len(train), len(dev)) == (90, 10)


def test_separate_dev_file_is_used_as_is(tmp_path):
    data = _write(tmp_path / "train.json", _rows("t", 50))
    dev = _write(tmp_path / "dev.json", _rows("d", 7))
    train_rows, dev_rows = ft.load_data(data, seed=1, dev_path=dev)
    assert len(train_rows) == 50 and [r["tokenized_text"][0] for r in dev_rows] == [f"d{i}" for i in range(7)]
    assert not {r["tokenized_text"][0] for r in train_rows} & {r["tokenized_text"][0] for r in dev_rows}


def test_manifest_is_copied_next_to_the_model(tmp_path):
    data_dir, out = tmp_path / "data", tmp_path / "model"
    data_dir.mkdir(), out.mkdir()
    (data_dir / "manifest.json").write_text('{"version": "train_v2"}', encoding="utf-8")
    ft.copy_data_manifest(data_dir / "train_gliner.json", out)
    assert json.loads((out / "training_data_manifest.json").read_text())["version"] == "train_v2"


def test_missing_manifest_is_not_an_error(tmp_path):
    ft.copy_data_manifest(tmp_path / "train.json", tmp_path)
    assert not (tmp_path / "training_data_manifest.json").exists()
