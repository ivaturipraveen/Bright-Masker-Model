"""One setting, MODEL_MODE, chooses which model the service runs: `urchade` or `nvidia`. The modes live in model_profiles.yaml.
MODEL_MODE unset = MODEL_PROFILE as it is. The service runs ONE model: the side-by-side second model is a local-only tool, not shipped."""
import importlib.util

import pytest

import model_profile as mp
from exceptions import ConfigValidationError


def _w(tmp_path):
    w = tmp_path / "nvidia_weights"; w.mkdir(exist_ok=True); return str(w)


def test_mode_unset_changes_nothing():
    env = {"MODEL_PROFILE": "nvidia"}
    assert dict(mp.apply_mode(env)) == env


def test_urchade_mode_runs_urchade(tmp_path):
    env = mp.apply_mode({"MODEL_MODE": "urchade", "MODEL_PROFILE": "nvidia"})
    assert env["MODEL_PROFILE"] == "urchade" and mp.activate(env).profile.name == "urchade"


def test_nvidia_mode_runs_nvidia(tmp_path):
    w = _w(tmp_path)
    active = mp.activate(mp.apply_mode({"MODEL_MODE": "nvidia", "NVIDIA_MODEL_PATH": w}))
    assert active.profile.name == "nvidia" and active.settings.fine_tuned_model_path == w


def test_mode_is_not_case_or_space_sensitive(tmp_path):
    assert mp.apply_mode({"MODEL_MODE": " Nvidia ", "NVIDIA_MODEL_PATH": _w(tmp_path)})["MODEL_PROFILE"] == "nvidia"


def test_unknown_mode_stops_startup_and_lists_the_valid_ones():
    with pytest.raises(ConfigValidationError, match="nvidia.*urchade"):
        mp.apply_mode({"MODEL_MODE": "gliner"})


def test_there_is_no_both_mode_in_the_shipped_service():
    with pytest.raises(ConfigValidationError, match="not defined"):
        mp.apply_mode({"MODEL_MODE": "both"})


def test_no_second_model_code_is_shipped():
    assert importlib.util.find_spec("second_model") is None
    import app
    assert not [r.path for r in app.app.routes if getattr(r, "path", "").startswith("/second")]


def test_cli_runs_the_same_model_profile_as_the_api(tmp_path, monkeypatch):
    import main
    from config import DEFAULT_ENTITIES_CONFIG
    monkeypatch.setenv("MODEL_MODE", "nvidia"); monkeypatch.setenv("NVIDIA_MODEL_PATH", _w(tmp_path))
    s = main._build_app_config(DEFAULT_ENTITIES_CONFIG)._settings
    assert s.model_profile == "nvidia" and s.fine_tuned_model_path == _w(tmp_path)
