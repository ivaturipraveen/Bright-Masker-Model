"""Model profiles (BM-140): one switch, MODEL_PROFILE, picks the NER model and everything that belongs to it (weights, score threshold, entity list).

The profiles are in model_profiles.yaml. The default profile (urchade) overrides nothing, so production behaviour is unchanged. A bad setting stops
startup with a clear message; there is no silent fallback to another model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import yaml

from config import Config
from exceptions import ConfigValidationError
from second_model import merged_entities_file

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_PROFILES = REPO_ROOT / "model_profiles.yaml"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    display_name: str
    badge: str
    model_path_env: Optional[str]
    threshold: Optional[float]
    extra_entities: Optional[Path]
    label_candidates: Optional[Path] = None      # BM-185: this model's look-alike map for the label resolver

    @property
    def merges_entities(self) -> bool:
        return self.extra_entities is not None


@dataclass(frozen=True)
class ActiveModel:
    profile: ModelProfile
    settings: Config
    base_entities_path: Path          # entities_config.yaml itself (settings may point at a merged copy)


def _load(path: Path) -> tuple[str, dict]:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    profiles = doc.get("profiles")
    if not isinstance(profiles, dict) or not profiles or doc.get("default_profile") not in profiles:
        raise ConfigValidationError(f"{path}: needs `profiles:` and a `default_profile:` that names one of them")
    return doc["default_profile"], profiles


def activate(env: Mapping[str, str], work_dir: Path, profiles_path: Path = DEFAULT_PROFILES) -> ActiveModel:
    default, profiles = _load(profiles_path)
    name = (env.get("MODEL_PROFILE") or "").strip() or default
    if name not in profiles:
        raise ConfigValidationError(f"MODEL_PROFILE '{name}' is not defined in {profiles_path.name}; valid: {', '.join(sorted(profiles))}")
    raw = profiles[name] or {}
    extra = raw.get("extra_entities")
    profile = ModelProfile(name=name, display_name=raw.get("display_name", name), badge=raw.get("badge", name),
                           model_path_env=raw.get("model_path_env"), threshold=raw.get("threshold"),
                           extra_entities=(REPO_ROOT / extra) if extra else None,
                           label_candidates=(REPO_ROOT / raw["label_candidates"]) if raw.get("label_candidates") else None)
    base = Config()
    overrides: dict = {}
    if profile.model_path_env:
        raw_path = (env.get(profile.model_path_env) or "").strip()
        path = Path(raw_path).expanduser() if raw_path else None
        if path is None or not path.is_dir():
            raise ConfigValidationError(f"MODEL_PROFILE={name} needs {profile.model_path_env} set to the folder with that model's weights (got {raw_path or 'nothing'})")
        overrides["fine_tuned_model_path"] = str(path)
    explicit = (env.get("GLINER_THRESHOLD") or "").strip()          # an explicit setting beats the profile's value
    if explicit:
        overrides["gliner_threshold"] = float(explicit)
    elif profile.threshold is not None:
        overrides["gliner_threshold"] = float(profile.threshold)
    explicit_map = (env.get("LABEL_RESOLVER_CANDIDATES_PATH") or "").strip()                                        # an explicit setting beats the profile
    if explicit_map:
        overrides["label_resolver_candidates_path"] = explicit_map
    elif profile.label_candidates is not None:
        overrides["label_resolver_candidates_path"] = str(profile.label_candidates)
    if profile.extra_entities is not None:
        if not profile.extra_entities.is_file():
            raise ConfigValidationError(f"profile {name}: extra_entities file {profile.extra_entities} not found")
        overrides["entities_config_path"] = str(merged_entities_file(base.entities_config_path, profile.extra_entities, work_dir))
    return ActiveModel(profile=profile, settings=Config(**overrides) if overrides else base, base_entities_path=base.entities_config_path)


def apply_mode(env: Mapping[str, str], profiles_path: Path = DEFAULT_PROFILES) -> Mapping[str, str]:
    """MODEL_MODE (urchade | nvidia | both, from model_profiles.yaml) -> the MODEL_PROFILE and SECOND_MODEL_* settings it stands for (BM-142).
    Returns `env` itself when MODEL_MODE is unset. An explicit SECOND_MODEL_* value in `env` beats the second profile's own."""
    mode = (env.get("MODEL_MODE") or "").strip().lower()
    if not mode:
        return env
    doc = yaml.safe_load(Path(profiles_path).read_text(encoding="utf-8")) or {}
    modes, profiles = doc.get("modes") or {}, doc.get("profiles") or {}
    if mode not in modes:
        raise ConfigValidationError(f"MODEL_MODE '{mode}' is not defined in {Path(profiles_path).name}; valid: {', '.join(sorted(modes))}")
    spec = modes[mode] or {}
    for key in ("profile", "second"):
        if spec.get(key) and spec[key] not in profiles:
            raise ConfigValidationError(f"{Path(profiles_path).name}: mode '{mode}' names a profile '{spec[key]}' that does not exist")
    out = dict(env)
    out["MODEL_PROFILE"] = spec["profile"]
    if not spec.get("second"):
        out["SECOND_MODEL_PATH"] = ""                      # the mode says no second model, whatever else is set
        return out
    prof = profiles[spec["second"]] or {}
    var = prof.get("model_path_env")
    path = (env.get("SECOND_MODEL_PATH") or (env.get(var) if var else "") or "").strip()
    if not path:
        raise ConfigValidationError(f"MODEL_MODE={mode} needs {var or 'SECOND_MODEL_PATH'} set to the folder with the second model's weights")
    out["SECOND_MODEL_PATH"] = path
    defaults = {"SECOND_MODEL_THRESHOLD": prof.get("threshold"), "SECOND_MODEL_NAME": prof.get("display_name"),
                "SECOND_MODEL_BADGE": prof.get("badge"),
                "SECOND_MODEL_ENTITIES_EXTRA": str(REPO_ROOT / prof["extra_entities"]) if prof.get("extra_entities") else None}
    for key, val in defaults.items():
        if val is not None and not (env.get(key) or "").strip():
            out[key] = str(val)
    return out
