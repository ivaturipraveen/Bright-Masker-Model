"""Loader and validator for the registry of new entities (train/dataset/data/new_entities.yaml). No policy here."""
from __future__ import annotations

from pathlib import Path

import yaml

REQUIRED = ("id", "tier", "display_name", "gliner_label", "source", "basis")


class RegistryError(ValueError):
    """The registry file is malformed; the build must stop rather than guess."""


def load_registry(path: Path) -> list[dict]:
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8")).get("new_entities") or []
    seen: set[str] = set()
    for e in items:
        eid = e.get("id")
        if not isinstance(eid, str) or not eid.strip():
            raise RegistryError(f"entry without an id: {e}")
        if e.get("tier") not in ("A", "B", "N"):
            raise RegistryError(f"{eid}: tier must be A, B or N (name parts)")
        missing = [k for k in REQUIRED if not str(e.get(k, "")).strip()]
        if missing:
            raise RegistryError(f"{eid}: missing {missing}")
        if e["source"] == "nemotron" and not e.get("nemotron_label"):
            raise RegistryError(f"{eid}: source nemotron needs nemotron_label")
        if e["source"] == "generator" and not e.get("generator"):
            raise RegistryError(f"{eid}: source generator needs generator")
        if e["source"] not in ("nemotron", "generator"):
            raise RegistryError(f"{eid}: unknown source {e['source']}")
        if eid in seen:
            raise RegistryError(f"duplicate id {eid}")
        seen.add(eid)
    return items
