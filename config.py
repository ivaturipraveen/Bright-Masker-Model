from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

from exceptions import ConfigValidationError
from models.schemas import MaskingStrategy

load_dotenv()

# Shipped in .env.example; encrypt-masked values would be guessable if it is ever used as a real key.
# Defaults are anchored to this file, not to the folder the program was started from (BM-076).
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ENTITIES_CONFIG = REPO_ROOT / "entities_config.yaml"
DEFAULT_NER_THRESHOLDS = REPO_ROOT / "ner_thresholds.json"

PLACEHOLDER_ENCRYPTION_KEY = "change-this-to-a-random-secret-key-in-production"


class MaskingConfig(BaseModel):
    strategy: MaskingStrategy
    format: str


class EvidencePolicy(BaseModel):
    authority: Literal["pattern", "ner", "hybrid"] = "pattern"
    validator: Optional[Literal["email", "luhn", "phone", "ssn", "mrn", "case_number", "aba", "vin"]] = None
    context: list[str] = []
    ner_min_score: Optional[float] = None
    # A regex value that fails this SHAPE check, with no keyword anchor and no context word, is a look-alike
    # (a timestamp is not a phone number) and is dropped (BM-081). Opt-in per entity; model spans are never dropped.
    fit_validator: Optional[Literal["phone_shape", "ssn_shape", "aba", "vin"]] = None


class EntityConfig(BaseModel):
    id: str
    display_name: str
    description: str = ""
    enabled: bool = True
    policy: list[str] = ["general"]
    priority: int = 5
    confidence_threshold: Optional[float] = None
    presidio_type: Optional[str] = None
    gliner_label: Optional[str] = None
    patterns: list[str] = []
    masking: MaskingConfig
    notes: str = ""
    counter_group: Optional[str] = None
    evidence: Optional[EvidencePolicy] = None
    gliner_threshold: Optional[float] = None
    # A model-found span of this entity is only believed when one of these whole words is near it; otherwise it
    # is relabelled to `fallback_entity` (never dropped, so the value is still masked). Near words also count as a vote.
    requires_context: list[str] = []
    fallback_entity: Optional[str] = None
    # Whole words that, near a value, are independent evidence FOR this entity (+1 support, any detector). Used where
    # one value is proposed under many labels by the same regex (P4) and the value alone says nothing about the label.
    vote_context: list[str] = []
    # Detectors whose span of this entity is dropped when no OTHER detector proposes the same entity on an overlapping
    # span (e.g. Presidio's spaCy model alone is wrong for organization_name 312 times in 321, BM-081).
    distrust_alone: list[Literal["regex", "presidio", "gliner"]] = []
    # ...unless the value still has this shape (a person's name tagged as an organization may be its only cover).
    distrust_unless: Optional[Literal["proper_name_shape"]] = None


class GlobalConfig(BaseModel):
    default_confidence_threshold: float = 0.85
    default_masking_strategy: str = "redact"
    language: str = "auto"
    enabled_policies: list[str] = []
    label_blocklist: list[str] = []
    no_multiline_entity_ids: list[str] = []


class Config:
    def __init__(self, **overrides: Any) -> None:
        def _s(key: str, env: str, default: str) -> str:
            return str(overrides[key]) if key in overrides else os.getenv(env, default)

        def _i(key: str, env: str, default: int) -> int:
            return int(overrides[key]) if key in overrides else int(os.getenv(env, str(default)))

        def _f(key: str, env: str, default: float) -> float:
            return float(overrides[key]) if key in overrides else float(os.getenv(env, str(default)))

        def _b(key: str, env: str, default: bool) -> bool:
            if key in overrides:
                return bool(overrides[key])
            return os.getenv(env, str(default)).lower() in ("true", "1", "yes")

        # ── Model ───────────────────────────────────────────────────────────
        self.gliner_model_name       = _s("gliner_model_name", "GLINER_MODEL_NAME", "urchade/gliner_large-v2.1")
        self.fine_tuned_model_path   = _s("fine_tuned_model_path", "FINE_TUNED_MODEL_PATH", "")
        self.gliner_threshold        = _f("gliner_threshold", "GLINER_THRESHOLD", 0.35)
        self.gliner_max_chunk_chars  = _i("gliner_max_chunk_chars", "GLINER_MAX_CHUNK_CHARS", 1200)
        self.gliner_chunk_overlap_chars = _i("gliner_chunk_overlap_chars", "GLINER_CHUNK_OVERLAP_CHARS", 100)
        # Max GLiNER chunk calls running at once across ALL requests (BM-040).
        self.ner_max_concurrency     = _i("ner_max_concurrency", "NER_MAX_CONCURRENCY", 4)

        self.ner_thresholds_path     = _s("ner_thresholds_path", "NER_THRESHOLDS_PATH",
                                          str(DEFAULT_NER_THRESHOLDS))

        # ── Pattern layer ───────────────────────────────────────────────────
        self.spacy_model_name   = "en_core_web_lg"
        self.presidio_min_score = _f("presidio_min_score", "PRESIDIO_MIN_SCORE", 0.6)
        self.presidio_nlp_engine = "spacy"
        # Presidio recognizers whose result comes from an NLP model (not a pattern or checksum): their
        # spans are source="ner", so they compete with GLiNER on confidence instead of beating it as "pattern".
        # Empty (legacy) by default: with GLiNER's saturated scores, "ner" lowered validation_v2 recall (BM-077);
        # enable e.g. PRESIDIO_MODEL_RECOGNIZERS=SpacyRecognizer once the evidence-tier merge is in.
        self.presidio_model_recognizers = frozenset(
            n.strip() for n in _s("presidio_model_recognizers", "PRESIDIO_MODEL_RECOGNIZERS",
                                  "").split(",") if n.strip())
        self.presidio_language  = "en"

        # ── Entity config ───────────────────────────────────────────────────
        self.entities_config_path = Path(
            _s("entities_config_path", "ENTITIES_CONFIG_PATH", str(DEFAULT_ENTITIES_CONFIG))
        )

        # ── Masking ─────────────────────────────────────────────────────────
        self.faker_seed      = _i("faker_seed", "FAKER_SEED", 42)
        self.encryption_key  = _s("encryption_key", "ENCRYPTION_KEY", PLACEHOLDER_ENCRYPTION_KEY)

        # ── Server ──────────────────────────────────────────────────────────
        self.log_level            = _s("log_level", "LOG_LEVEL", "INFO")
        self.log_format           = "json"
        self.max_text_chars       = _i("max_text_chars", "MAX_TEXT_CHARS", 500_000)
        self.batch_max_concurrency = _i("batch_max_concurrency", "BATCH_MAX_CONCURRENCY", 4)
        # Max /mask requests in flight (processing + waiting); over it the service answers 429. 0 = unlimited (BM-141).
        self.mask_max_inflight = _i("mask_max_inflight", "MASK_MAX_INFLIGHT", 0)
        # Seconds a client is told to wait before retrying after a 429 (Retry-After header).
        self.mask_retry_after_sec = _i("mask_retry_after_sec", "MASK_RETRY_AFTER_SEC", 2)
        self.warmup_text          = "Warm-up: John Smith, john@example.com, (555) 010-0100."

        # ── Bright Shield remote (optional — leave BRIGHT_SHIELD_BASE_URL empty for local-only) ──
        self.bright_shield_base_url         = _s("bright_shield_base_url", "BRIGHT_SHIELD_BASE_URL", "").rstrip("/")
        self.bright_shield_proxy_path       = "/proxy/bright-shield"
        self.bright_shield_proxy_enabled    = True
        self.bright_shield_health_timeout_sec = 10.0
        self.bright_shield_mask_timeout_sec   = 60.0
        self.ui_health_timeout_ms             = 8000

        # ── UI labels (hardcoded — not env-configurable) ────────────────────
        self.app_title          = "Bright Masker"
        self.page_title         = "Bright Masker — PII Detection"
        self.comparison_subtitle = (
            "Side-by-side: GLiNER Fine-tuned (local) vs. Bright Shield API — same input, both in parallel."
        )
        self.local_model_name         = "GLiNER Fine-tuned"
        self.local_model_badge        = "GLiNER Fine-tuned · local"
        self.local_model_desc         = "105 entity types · fine-tuned · no LLM"
        self.remote_model_name        = "Bright Shield"
        self.remote_model_badge       = "Bright Shield · API"
        self.remote_model_desc        = "Bright Shield PII Detection API"
        self.remote_model_offline_label = "Bright Shield · offline"


class AppConfig:
    def __init__(
        self,
        settings: Optional[Config] = None,
        entities_config_path: Optional[Path] = None,
    ) -> None:
        self._settings = settings or Config()
        if entities_config_path is not None:
            self._settings.entities_config_path = Path(entities_config_path)
        self._entities: list[EntityConfig] = []
        self._global_config: GlobalConfig = GlobalConfig()
        self.load()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._settings, name)

    def load(self) -> "AppConfig":
        self._entities = self.load_entities()
        return self

    def load_entities(self) -> list[EntityConfig]:
        path = self._settings.entities_config_path
        if not path.exists():
            raise ConfigValidationError(f"entities_config.yaml not found at {path}")

        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)

        self._global_config = GlobalConfig(**data.get("global", {}))
        active_policies: set[str] = set(self._global_config.enabled_policies)

        raw_by_id = {r.get("id"): r for r in data.get("entities", [])}
        entities: list[EntityConfig] = []
        for raw in data.get("entities", []):
            entity_id = raw.get("id", "unknown")
            try:
                entity = EntityConfig(**raw)
            except Exception as exc:
                raise ConfigValidationError(
                    f"Invalid entity config for '{entity_id}': {exc}"
                ) from exc
            if entity.fallback_entity:
                target = raw_by_id.get(entity.fallback_entity)
                if target is None or target.get("requires_context"):
                    raise ConfigValidationError(
                        f"Entity '{entity.id}': fallback_entity '{entity.fallback_entity}' must be another entity "
                        f"defined in the yaml and not itself context-gated")
                if not entity.requires_context:
                    raise ConfigValidationError(f"Entity '{entity.id}': fallback_entity needs requires_context")
            if not entity.enabled:
                continue
            if active_policies and not set(entity.policy).intersection(active_policies):
                continue
            entities.append(entity)

        ids = {e.id for e in entities}
        for e in entities:
            if e.requires_context and not e.fallback_entity:
                raise ConfigValidationError(f"Entity '{e.id}': requires_context needs a fallback_entity")
            if e.fallback_entity and e.fallback_entity not in ids:
                raise ConfigValidationError(
                    f"Entity '{e.id}': fallback_entity '{e.fallback_entity}' is disabled or removed by the active policies")

        tp = str(self._settings.ner_thresholds_path)
        labels = {}
        if tp and Path(tp).exists():
            with open(tp, encoding="utf-8") as fh:
                labels = json.load(fh).get("labels", {})
        for e in entities:
            cal = labels.get(e.id, {})
            if e.gliner_threshold is None and "threshold" in cal:
                e.gliner_threshold = float(cal["threshold"])
            if e.evidence and e.evidence.ner_min_score is None and "contest" in cal:
                e.evidence.ner_min_score = float(cal["contest"])
        return entities

    @property
    def global_config(self) -> GlobalConfig:
        return self._global_config

    @property
    def entities(self) -> list[EntityConfig]:
        return self._entities

    @property
    def entities_by_id(self) -> dict[str, EntityConfig]:
        return {e.id: e for e in self._entities}

    @property
    def presidio_entity_map(self) -> dict[str, str]:
        return {e.presidio_type: e.id for e in self._entities if e.presidio_type}

    @property
    def gliner_label_to_entity_id(self) -> dict[str, str]:
        return {(e.gliner_label or e.display_name): e.id for e in self._entities}

    def get_confidence_threshold(self, entity_id: str) -> float:
        entity = self.entities_by_id.get(entity_id)
        if entity and entity.confidence_threshold is not None:
            return entity.confidence_threshold
        return self._global_config.default_confidence_threshold

    def gliner_threshold_for(self, entity_id: str) -> float:
        entity = self.entities_by_id.get(entity_id)
        if entity and entity.gliner_threshold is not None:
            return entity.gliner_threshold
        return self._settings.gliner_threshold

    @property
    def gliner_floor(self) -> float:
        return min([self._settings.gliner_threshold]
                   + [e.gliner_threshold for e in self._entities if e.gliner_threshold is not None])
