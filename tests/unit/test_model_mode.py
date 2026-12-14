"""BM-142: one setting, MODEL_MODE, chooses what the service runs: `urchade` only, `nvidia` only, or `both` side by side.
The modes live in model_profiles.yaml. MODEL_MODE unset = today's behaviour (MODEL_PROFILE and SECOND_MODEL_* as they are)."""
import pytest

import model_profile as mp
import second_model
from exceptions import ConfigValidationError


def _w(tmp_path):
    w = tmp_path / "nvidia_weights"; w.mkdir(exist_ok=True); return str(w)


def test_mode_unset_changes_nothing():
    env = {"MODEL_PROFILE": "nvidia", "SECOND_MODEL_PATH": "/x"}
    assert dict(mp.apply_mode(env)) == env


def test_urchade_mode_runs_urchade_only_even_if_a_second_path_is_set(tmp_path):
    env = mp.apply_mode({"MODEL_MODE": "urchade", "MODEL_PROFILE": "nvidia", "SECOND_MODEL_PATH": _w(tmp_path)})
    assert env["MODEL_PROFILE"] == "urchade" and not env["SECOND_MODEL_PATH"]
    assert mp.activate(env, tmp_path).profile.name == "urchade"
    assert second_model.SecondModelSettings.from_env(env) is None


def test_nvidia_mode_runs_nvidia_only(tmp_path):
    w = _w(tmp_path)
    env = mp.apply_mode({"MODEL_MODE": "nvidia", "NVIDIA_MODEL_PATH": w})
    active = mp.activate(env, tmp_path)
    assert active.profile.name == "nvidia" and active.settings.fine_tuned_model_path == w
    assert second_model.SecondModelSettings.from_env(env) is None


def test_both_mode_runs_urchade_as_main_and_nvidia_as_second(tmp_path):
    w = _w(tmp_path)
    env = mp.apply_mode({"MODEL_MODE": "both", "NVIDIA_MODEL_PATH": w})
    assert mp.activate(env, tmp_path).profile.name == "urchade"
    sec = second_model.SecondModelSettings.from_env(env)
    assert str(sec.model_path) == w and sec.threshold == 0.3                # the nvidia profile's own threshold
    assert sec.extra_entities_path.name == "entities_extra_nvidia.yaml" and sec.name == "NVIDIA GLiNER fine-tuned"


def test_an_explicit_second_threshold_beats_the_profile(tmp_path):
    env = mp.apply_mode({"MODEL_MODE": "both", "NVIDIA_MODEL_PATH": _w(tmp_path), "SECOND_MODEL_THRESHOLD": "0.5"})
    assert second_model.SecondModelSettings.from_env(env).threshold == 0.5


def test_mode_is_not_case_or_space_sensitive(tmp_path):
    assert mp.apply_mode({"MODEL_MODE": " Nvidia ", "NVIDIA_MODEL_PATH": _w(tmp_path)})["MODEL_PROFILE"] == "nvidia"


def test_both_without_the_nvidia_weights_stops_startup(tmp_path):
    with pytest.raises(ConfigValidationError, match="NVIDIA_MODEL_PATH"):
        mp.apply_mode({"MODEL_MODE": "both"})


def test_unknown_mode_stops_startup_and_lists_the_valid_ones():
    with pytest.raises(ConfigValidationError, match="both.*nvidia.*urchade"):
        mp.apply_mode({"MODEL_MODE": "gliner"})
