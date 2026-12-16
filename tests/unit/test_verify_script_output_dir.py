"""BM-121: scripts/verify_and_debug_pipeline.py wrote its result CSVs beside itself, inside the repo (CLAUDE.md rule 8: no run outputs in the repos).
The output folder now comes from MASKER_RESULTS_DIR and the script refuses to start without it."""
import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify_and_debug_pipeline.py"


def _load(monkeypatch, results_dir):
    monkeypatch.setenv("MASK_API_BASE_URL", "http://127.0.0.1:9")
    if results_dir is None:
        monkeypatch.delenv("MASKER_RESULTS_DIR", raising=False)
    else:
        monkeypatch.setenv("MASKER_RESULTS_DIR", str(results_dir))
    spec = importlib.util.spec_from_file_location("verify_script_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_refuses_to_start_without_a_results_folder(monkeypatch):
    with pytest.raises(SystemExit) as e:
        _load(monkeypatch, None)
    assert "MASKER_RESULTS_DIR" in str(e.value)


def test_results_go_to_the_given_folder_not_the_repo(monkeypatch, tmp_path):
    mod = _load(monkeypatch, tmp_path)
    assert Path(mod.RESULTS_DIR) == tmp_path
    assert SCRIPT.parent not in Path(mod.RESULTS_DIR).parents and Path(mod.RESULTS_DIR) != SCRIPT.parent
