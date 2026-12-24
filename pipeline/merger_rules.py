"""Rule data for the span merger (data/merger_rules.yaml): entity-id sets, word blocklists, per-entity prefix regexes and one confidence floor.
Loaded once when the module is imported. A missing or malformed file stops startup (no silent default)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from exceptions import ConfigValidationError

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "merger_rules.yaml"
_SETS = ("name_entity_ids", "alpha_reject_entity_ids", "numeric_entity_ids", "label_word_entity_ids", "person_name_blocklist", "ner_common_word_blocklist")


@dataclass(frozen=True)
class MergerRules:
    name_entity_ids: frozenset[str]
    name_wins_min_confidence: float
    alpha_reject_entity_ids: frozenset[str]
    numeric_entity_ids: frozenset[str]
    label_word_entity_ids: frozenset[str]
    person_name_blocklist: frozenset[str]
    ner_common_word_blocklist: frozenset[str]
    ner_prefix_required: dict[str, re.Pattern]


def load_merger_rules(path: Path) -> MergerRules:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("the top level must be a mapping")
        unknown = set(raw) - set(_SETS) - {"name_wins_min_confidence", "ner_prefix_required"}
        if unknown:
            raise ValueError(f"unknown keys: {sorted(unknown)}")
        sets = {}
        for key in _SETS:
            vals = raw[key]
            if not isinstance(vals, list) or not vals or not all(isinstance(v, str) and v for v in vals):
                raise ValueError(f"`{key}` must be a non-empty list of strings")
            sets[key] = frozenset(vals)
        conf = raw["name_wins_min_confidence"]
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 < conf <= 1:
            raise ValueError("`name_wins_min_confidence` must be a number above 0 and at most 1")
        prefixes = raw["ner_prefix_required"]
        if not isinstance(prefixes, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in prefixes.items()):
            raise ValueError("`ner_prefix_required` must map an entity id to a regex string")
        compiled = {k: re.compile(v, re.IGNORECASE) for k, v in prefixes.items()}
    except (OSError, KeyError, ValueError, re.error, yaml.YAMLError) as exc:
        raise ConfigValidationError(f"merger rules file {path} is missing or invalid ({type(exc).__name__}: {exc})") from exc
    return MergerRules(sets["name_entity_ids"], float(conf), sets["alpha_reject_entity_ids"], sets["numeric_entity_ids"], sets["label_word_entity_ids"],
                       sets["person_name_blocklist"], sets["ner_common_word_blocklist"], compiled)


RULES = load_merger_rules(Path(os.environ.get("MERGER_RULES_PATH") or DEFAULT_PATH))
