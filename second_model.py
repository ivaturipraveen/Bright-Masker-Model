"""A second NER model (the NVIDIA fine-tune) running next to the main one, so the UI can show both side by side (BM-139).

Off unless SECOND_MODEL_PATH is set. When on, it has its own pipeline: its own weights, its own entity list (the main list plus the entities in
entities_extra_nvidia.yaml) and its own score threshold, because the two models' scores are on different scales. Nothing is shared with the main pipeline
except the code. A bad setting stops startup with a clear message; there is no silent fallback to the main model.

  SECOND_MODEL_PATH        folder with the second model's weights (required to switch the feature on)
  SECOND_MODEL_THRESHOLD   global score threshold for that model, 0 to 1 (required when the path is set)
  SECOND_MODEL_ENTITIES_EXTRA   yaml with the added entities (default: entities_extra_nvidia.yaml next to this file)
  SECOND_MODEL_NAME / _BADGE / _DESC, MAIN_MODEL_NAME / _BADGE   panel labels in the UI (left blank = the active model profile's name)
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from config import AppConfig, Config
from exceptions import ConfigValidationError

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_EXTRA = REPO_ROOT / "entities_extra_nvidia.yaml"
DEFAULT_LABEL_CANDIDATES = REPO_ROOT / "data" / "label_candidates" / "nvidia.json"      # BM-185: the label resolver's look-alike map for this model


@dataclass(frozen=True)
class SecondModelSettings:
    model_path: Path
    extra_entities_path: Path
    threshold: float
    name: str
    badge: str
    desc: str
    main_name: str
    main_badge: str
    label_candidates_path: Path = DEFAULT_LABEL_CANDIDATES

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Optional["SecondModelSettings"]:
        raw = (env.get("SECOND_MODEL_PATH") or "").strip()
        if not raw:
            return None
        path = Path(raw).expanduser()
        if not path.is_dir():
            raise ConfigValidationError(f"SECOND_MODEL_PATH {path} is not a folder with model weights")
        try:
            thr = float(env.get("SECOND_MODEL_THRESHOLD", ""))
        except ValueError:
            thr = -1.0
        if not 0.0 <= thr <= 1.0:
            raise ConfigValidationError("SECOND_MODEL_THRESHOLD must be set to a number between 0 and 1 (the second model's scores differ from the main model's)")
        extra = Path(env.get("SECOND_MODEL_ENTITIES_EXTRA") or DEFAULT_EXTRA).expanduser()
        if not extra.is_file():
            raise ConfigValidationError(f"SECOND_MODEL_ENTITIES_EXTRA {extra} not found")
        return cls(model_path=path, extra_entities_path=extra, threshold=thr,
                   name=env.get("SECOND_MODEL_NAME") or path.name,
                   badge=env.get("SECOND_MODEL_BADGE") or f"{env.get('SECOND_MODEL_NAME') or path.name} · local",
                   desc=env.get("SECOND_MODEL_DESC") or "local inference",
                   main_name=env.get("MAIN_MODEL_NAME") or "", main_badge=env.get("MAIN_MODEL_BADGE") or "",
                   label_candidates_path=Path(env.get("SECOND_MODEL_LABEL_CANDIDATES") or DEFAULT_LABEL_CANDIDATES).expanduser())


@dataclass
class SecondModel:
    """The running second model: settings, its own entity configuration and its own pipeline."""
    settings: SecondModelSettings
    config: AppConfig
    pipeline: Any


def merged_entities_file(base: Path, extra: Path, out_dir: Path) -> Path:
    """Write base entities + extra entities as one yaml in out_dir and return its path. An id that exists in both is an error."""
    doc = yaml.safe_load(Path(base).read_text(encoding="utf-8")); added = (yaml.safe_load(Path(extra).read_text(encoding="utf-8")) or {}).get("entities")
    if not isinstance(doc, dict) or not isinstance(doc.get("entities"), list) or not isinstance(added, list):
        raise ConfigValidationError(f"{base} and {extra} must both hold an `entities:` list")
    have = {e["id"] for e in doc["entities"]}; clash = sorted(have & {e["id"] for e in added})
    if clash:
        raise ConfigValidationError(f"entities in {extra} already exist in {base}: {clash}")
    doc["entities"] = doc["entities"] + added
    out = Path(out_dir) / "entities_config_second_model.yaml"
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=10_000), encoding="utf-8")
    return out


def build_second_model(settings: SecondModelSettings, base_entities_path: Path, work_dir: Path) -> SecondModel:
    """Config and pipeline object for the second model (the model itself loads on first use / at startup via pipeline._ensure_initialized)."""
    from pipeline.orchestrator import PiiMaskingPipeline
    merged = merged_entities_file(base_entities_path, settings.extra_entities_path, work_dir)
    cfg = AppConfig(settings=Config(fine_tuned_model_path=str(settings.model_path), gliner_threshold=settings.threshold, entities_config_path=str(merged),
                                label_resolver_candidates_path=str(settings.label_candidates_path)))
    return SecondModel(settings=settings, config=cfg, pipeline=PiiMaskingPipeline(cfg))


def new_work_dir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="second_model_")
