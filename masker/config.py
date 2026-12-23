"""Loads config.yaml. Anything invalid stops the start."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from masker.validators import VALIDATORS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


class ConfigError(Exception):
    """The service must not start with this configuration."""


@dataclass(frozen=True)
class Service:
    """The `service` block of config.yaml; the fields are described there."""
    device: str
    chunk_chars: int
    chunk_overlap_chars: int
    max_labels_per_call: int
    model_concurrency: int
    leftover_context_chars: int
    context_chars_before: int
    context_chars_after: int
    repeat_min_chars: int
    max_text_chars: int
    max_inflight: int
    deadline_sec: float
    retry_after_sec: int
    log_level: str


@dataclass(frozen=True)
class ModelInfo:
    name: str
    display_name: str
    path: str
    threshold: float


@dataclass(frozen=True)
class Entity:
    """One entry of `entities` in config.yaml; the fields are described there."""
    id: str
    display_name: str
    gliner_label: str
    token: str
    policy: tuple[str, ...] = ()
    description: str = ""
    models: tuple[str, ...] = ()
    on_request_only: bool = False
    single_line: bool = False
    counter_group: str = ""                              # entities of one group share their numbering
    strip_leading_words: tuple[str, ...] = ()            # "Dr." is not part of a name
    requires_context: tuple[str, ...] = ()               # the label needs one of these words nearby, else it becomes fallback_entity
    fallback_entity: str = ""
    patterns: tuple[re.Pattern, ...] = ()
    check: str = ""
    priority: int = 0

    @property
    def proven(self) -> bool:
        return bool(self.patterns)


@dataclass(frozen=True)
class Config:
    model: ModelInfo
    service: Service
    entities: dict[str, Entity]                          # the ones the running model or a regex can find
    fallback_entity: Entity
    label_groups: list[list[str]]
    categories: list[dict]

    def model_knows(self, entity: Entity) -> bool:
        return not entity.models or self.model.name in entity.models

    def entity(self, entity_id: str) -> Entity:
        return self.entities.get(entity_id) or self.fallback_entity

    def asked(self, selected: frozenset[str] | None) -> frozenset[str]:
        """The entities to look for: the request's selection, or everything that is not on_request_only."""
        return selected if selected is not None else frozenset(e.id for e in self.entities.values() if not e.on_request_only)


def load_config(path: Path = DEFAULT_CONFIG, env: Mapping[str, str] = os.environ) -> Config:
    try:
        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        everything = {e["id"]: _entity(e) for e in doc["entities"]}
        if len(everything) != len(doc["entities"]):
            raise ConfigError("an entity id is listed twice")
        for name in [doc["fallback_entity"]] + [e.fallback_entity for e in everything.values() if e.requires_context]:
            if name not in everything:
                raise ConfigError(f"fallback_entity '{name}' is not an entity")
        name = env.get("MODEL", "").strip() or doc["model"]
        if name not in doc["models"]:
            raise ConfigError(f"model '{name}' is not one of {sorted(doc['models'])}")
        model = ModelInfo(name=name, **doc["models"][name])
        entities = {e.id: e for e in everything.values() if e.proven or not e.models or name in e.models}
        return Config(model, Service(**_with_env(doc["service"], env)), entities, everything[doc["fallback_entity"]],
                      doc["label_groups"], doc["categories"])
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: {type(exc).__name__}: {exc}") from exc


def _with_env(service: dict, env: Mapping[str, str]) -> dict:
    out = dict(service)
    for name, default in service.items():
        raw = env.get(name.upper(), "").strip()
        if raw:
            try:
                out[name] = type(default)(raw)
            except ValueError as exc:
                raise ConfigError(f"{name.upper()}={raw!r} is not a valid {type(default).__name__}") from exc
    return out


def _entity(raw: dict) -> Entity:
    raw = dict(raw)
    try:
        patterns = tuple(_compile(p) for p in raw.pop("patterns", []))
        entity = Entity(patterns=patterns, **{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    except (TypeError, re.error) as exc:
        raise ConfigError(f"entity '{raw.get('id')}': {exc}") from exc
    if entity.check and entity.check not in VALIDATORS:
        raise ConfigError(f"entity '{entity.id}': unknown check '{entity.check}'")
    return entity


def _compile(pattern: str | dict) -> re.Pattern:
    """A regex, or {regex: ..., case: sensitive}. Case is ignored by default."""
    if isinstance(pattern, str):
        pattern = {"regex": pattern}
    flags = re.MULTILINE if pattern.get("case") == "sensitive" else re.MULTILINE | re.IGNORECASE
    return re.compile(pattern["regex"], flags)
