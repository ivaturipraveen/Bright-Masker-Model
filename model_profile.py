"""Model profiles: one switch, MODEL_MODE, picks the NER model and everything that belongs to it (weights, score threshold, entity list, masking
design).

The profiles are in model_profiles.yaml. A bad setting stops startup with a clear message; there is no silent fallback to another model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import yaml

from config import Config
from exceptions import ConfigValidationError

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_PROFILES = REPO_ROOT / "model_profiles.yaml"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    display_name: str
    badge: str
    model_path_env: Optional[str]
    threshold: Optional[float]
    label_candidates: Optional[Path] = None      # this model's look-alike map for the label resolver


@dataclass(frozen=True)
class ActiveModel:
    profile: ModelProfile
    settings: Config
    base_entities_path: Path          # entities_config.yaml


def _load(path: Path) -> tuple[str, dict]:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    profiles = doc.get("profiles")
    if not isinstance(profiles, dict) or not profiles or doc.get("default_profile") not in profiles:
        raise ConfigValidationError(f"{path}: needs `profiles:` and a `default_profile:` that names one of them")
    return doc["default_profile"], profiles


def _weights_dir(raw: dict, env: Mapping[str, str]) -> str:
    return (env.get(raw.get("model_path_env") or "FINE_TUNED_MODEL_PATH") or "").strip() or raw["model_path"]


def weights_source(env: Mapping[str, str], profiles_path: Path = DEFAULT_PROFILES) -> tuple[str, str]:
    """(local weights folder, folder in the S3 bucket) of the model the switch picks; run.sh downloads the weights with it."""
    default, profiles = _load(profiles_path)
    raw = profiles[(apply_mode(env, profiles_path).get("MODEL_PROFILE") or "").strip() or default]
    folder = _weights_dir(raw, env).rstrip("/")
    return folder, (env.get(raw["s3_prefix_env"]) or "").strip().rstrip("/") or f"models/{Path(folder).name}"


def activate(env: Mapping[str, str], profiles_path: Path = DEFAULT_PROFILES) -> ActiveModel:
    default, profiles = _load(profiles_path)
    name = (env.get("MODEL_PROFILE") or "").strip() or default
    if name not in profiles:
        raise ConfigValidationError(f"MODEL_PROFILE '{name}' is not defined in {profiles_path.name}; valid: {', '.join(sorted(profiles))}")
    raw = profiles[name] or {}
    profile = ModelProfile(name=name, display_name=raw.get("display_name", name), badge=raw.get("badge", name),
                           model_path_env=raw.get("model_path_env"), threshold=raw.get("threshold"),
                           label_candidates=(REPO_ROOT / raw["label_candidates"]) if raw.get("label_candidates") else None)
    base = Config()
    overrides: dict = {"model_profile": name}      # the entities of this profile load from entities_config.yaml (one file)
    if design := (env.get("MASK_DESIGN") or "").strip() or raw.get("mask_design"):
        overrides["mask_design"] = design.lower()
    overrides["ner_single_call"] = bool(raw.get("ner_single_call", False))
    if profile.model_path_env:
        path = REPO_ROOT / Path(_weights_dir(raw, env)).expanduser()
        if not path.is_dir():
            raise ConfigValidationError(f"MODEL_PROFILE={name}: no weights at {path}; put them there or set {profile.model_path_env} to their folder")
        overrides["fine_tuned_model_path"] = str(path)
    explicit = (env.get(raw.get("threshold_env") or "GLINER_THRESHOLD") or "").strip()          # an explicit setting beats the profile's value
    if explicit:
        overrides["gliner_threshold"] = float(explicit)
    elif profile.threshold is not None:
        overrides["gliner_threshold"] = float(profile.threshold)
    explicit_map = (env.get("LABEL_RESOLVER_CANDIDATES_PATH") or "").strip()                                        # an explicit setting beats the profile
    if explicit_map:
        overrides["label_resolver_candidates_path"] = explicit_map
    elif profile.label_candidates is not None:
        overrides["label_resolver_candidates_path"] = str(profile.label_candidates)
    return ActiveModel(profile=profile, settings=Config(**overrides), base_entities_path=base.entities_config_path)


def apply_mode(env: Mapping[str, str], profiles_path: Path = DEFAULT_PROFILES) -> Mapping[str, str]:
    """MODEL_MODE (urchade | nvidia, from model_profiles.yaml) -> the MODEL_PROFILE it stands for. Returns `env` itself when MODEL_MODE is unset."""
    mode = (env.get("MODEL_MODE") or "").strip().lower()
    if not mode:
        return env
    doc = yaml.safe_load(Path(profiles_path).read_text(encoding="utf-8")) or {}
    modes, profiles = doc.get("modes") or {}, doc.get("profiles") or {}
    if mode not in modes:
        raise ConfigValidationError(f"MODEL_MODE '{mode}' is not defined in {Path(profiles_path).name}; valid: {', '.join(sorted(modes))}")
    profile = (modes[mode] or {}).get("profile")
    if profile not in profiles:
        raise ConfigValidationError(f"{Path(profiles_path).name}: mode '{mode}' names a profile '{profile}' that does not exist")
    out = dict(env)
    out["MODEL_PROFILE"] = profile
    return out
