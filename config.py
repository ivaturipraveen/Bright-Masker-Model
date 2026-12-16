from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from exceptions import ConfigValidationError
from models.schemas import MaskingStrategy
from strategies.masking_strategies import validate_style
from utils.pattern_lint import lint_regex, lint_strict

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


class PatternSpec(BaseModel):
    """One regex of an entity. In the yaml it is a plain string, or a mapping with per-pattern options (BM-151).
    Group 1 (if any) is the masked value."""
    model_config = ConfigDict(extra="forbid")
    regex: str
    # Compile flag for THIS pattern; None = global.pattern_case. A pattern with upper-case-only classes ([A-Z]{2}, AL|AK|...)
    # needs `sensitive`, or the global IGNORECASE makes "in" a state and "number" an id (RC1).
    case: Optional[Literal["sensitive", "insensitive"]] = None
    # The captured value must contain a digit; a keyword + free-word value ("MEDICAL RECORD# number") is otherwise an id (RC2).
    needs_digit: bool = False
    # Like needs_digit but looser: the value must have ONE of these traits, i.e. look like a secret and not like a plain word (BM-179).
    # digit: 0-9; symbol: a character that is not a letter or digit; inner_upper: a capital letter that is not the first character.
    needs_any: list[Literal["digit", "symbol", "inner_upper"]] = []
    # Leak-averse rule (R2-3): the value is masked UNLESS it is one of global.non_secret_words (an ordinary word that follows the keyword in prose).
    skip_non_secret_words: bool = False
    # Longest value THIS pattern can capture when it is not the entity's (max_value_chars, BM-174); see EntityConfig.max_value_chars.
    max_value_chars: Optional[int] = Field(default=None, ge=16)

    def value_ok(self, value: str, prose_punctuation: str = "", non_secret_words: frozenset = frozenset()) -> bool:
        """True when the captured value passes the pattern's value-shape requirements (none set = always).
        `symbol` ignores global.prose_punctuation (a full stop after "secure" is a sentence end, not a password symbol);
        `inner_upper` needs a lower-case letter too (BEFORE is an ALL-CAPS word, xXyY is a password)."""
        if self.needs_digit and not any(c.isdigit() for c in value):
            return False
        if self.skip_non_secret_words and value.lower().strip(prose_punctuation) in non_secret_words:
            return False
        if self.needs_any:
            traits = {"digit": any(c.isdigit() for c in value),
                      "symbol": any(not c.isalnum() and c not in prose_punctuation for c in value),
                      "inner_upper": any(c.islower() for c in value) and any(c.isupper() for c in value[1:])}
            return any(traits[t] for t in self.needs_any)
        return True

    @field_validator("regex")
    @classmethod
    def _regex_compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"invalid regex {v[:60]!r}: {exc}") from exc
        return v


class EntityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    display_name: str
    description: str = ""
    enabled: bool = True
    policy: list[str] = ["general"]
    priority: int = 5
    presidio_type: Optional[str] = None
    gliner_label: Optional[str] = None
    patterns: list[PatternSpec] = []
    masking: MaskingConfig
    notes: str = ""
    counter_group: Optional[str] = None
    evidence: Optional[EvidencePolicy] = None
    gliner_threshold: Optional[float] = None
    # Longest value (characters) the entity's regexes can capture; the repeats in `patterns` are bounded to it (BM-174). Unset = global.default_max_value_chars.
    # A captured value that reaches it may have been cut, so the pattern layer logs an ERROR and counts it (/health bound_hit_total).
    max_value_chars: Optional[int] = Field(default=None, ge=16)
    # A model-found span of this entity is only believed when one of these whole words is near it; otherwise it
    # is relabelled to `fallback_entity` (never dropped, so the value is still masked). Near words also count as a vote.
    requires_context: list[str] = []
    fallback_entity: Optional[str] = None
    # Entities whose spans may be relabelled INTO this one after detection (the order-id rule turns a card-looking number into this entity). A request that
    # selects this entity must therefore also run those detectors (BM-191); AppConfig.detection_ids adds them.
    relabel_from: list[str] = []
    # Whole words that, near a value, are independent evidence FOR this entity (+1 support, any detector). Used where
    # one value is proposed under many labels by the same regex (P4) and the value alone says nothing about the label.
    vote_context: list[str] = []
    # Detectors whose span of this entity is dropped when no OTHER detector proposes the same entity on an overlapping
    # span (e.g. Presidio's spaCy model alone is wrong for organization_name 312 times in 321, BM-081).
    distrust_alone: list[Literal["regex", "presidio", "gliner"]] = []
    # ...unless the value still has this shape (a person's name tagged as an organization may be its only cover).
    distrust_unless: Optional[str] = None                 # a name in pipeline.validators.VALIDATORS (checked at load)

    @field_validator("distrust_unless")
    @classmethod
    def _known_validator(cls, v):
        from pipeline.validators import VALIDATORS            # imported here: pipeline imports config
        if v is not None and v not in VALIDATORS:
            raise ValueError(f"distrust_unless '{v}' is not a validator (known: {sorted(VALIDATORS)})")
        return v

    # A MODEL span of this entity whose whole text is "<determiner> <role word>" ("the applicant") is a role, not a name, and is
    # dropped (owner policy 15 Dec). A role followed by a real name keeps the name. Both lists are data; matching is whole-phrase,
    # case-insensitive, with an optional plural / possessive ending.
    deny_role_words: list[str] = []
    # Leading whole words that are NOT part of the value (owner policy 16 Dec: "Dr." is not part of a name). Cut from the front of any span of this
    # entity, from any layer, after the merge; an optional "." and the space after the word go with it. A span that would be left empty is kept as is.
    strip_leading_words: list[str] = []
    role_determiners: list[str] = []
    _role_phrase_re: Optional["re.Pattern[str]"] = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _build_role_phrase_re(self):
        if self.role_determiners and not self.deny_role_words:
            raise ValueError("role_determiners needs deny_role_words")
        if self.deny_role_words:
            alt = lambda ws: "|".join(re.escape(w.strip()) for w in sorted(ws, key=len, reverse=True))
            det = rf"(?:(?:{alt(self.role_determiners)})\s+)?" if self.role_determiners else ""
            self._role_phrase_re = re.compile(rf"^{det}(?:{alt(self.deny_role_words)})s?['\u2019]?s?$", re.IGNORECASE)
        return self

    def is_role_phrase(self, text: str) -> bool:
        return self._role_phrase_re is not None and self._role_phrase_re.match(text.strip()) is not None

    @field_validator("patterns", mode="before")
    @classmethod
    def _plain_string_is_a_pattern(cls, v):
        return [{"regex": p} if isinstance(p, str) else p for p in v or []]


class GlobalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pattern_case: Literal["sensitive", "insensitive"] = "insensitive"
    # Linear-time lint of every regex at startup (utils/pattern_lint.py): every repeat bounded, widest match <= pattern_max_width,
    # a chain of nested repeats whose counts multiply to more than pattern_nested_product_max needs a reason in pattern_lint_allow ("entity#index": why).
    pattern_max_width: int = 65536
    pattern_nested_product_max: int = Field(default=1024, ge=1)
    prose_punctuation: str = ".,;:-'"      # characters that do not count as a `symbol` for PatternSpec.needs_any
    default_max_value_chars: int = Field(default=256, ge=16)         # max_value_chars of an entity that sets none
    pattern_lint_allow: dict[str, str] = {}
    # Words that follow a secret keyword in ordinary prose ("password will be", "password manager"); a pattern with skip_non_secret_words masks every other value.
    non_secret_words: list[str] = []
    # BM-185: yaml patterns whose ambiguity (utils/pattern_lint.lint_strict) was reviewed and timed by the stdlib-re gate; every other pattern must pass the strict rule.
    pattern_ambiguity_reviewed: list[str] = []

    @field_validator("non_secret_words")
    @classmethod
    def _words_are_clean(cls, v: list[str]) -> list[str]:
        bad = [w for w in v if not w.strip() or w != w.lower() or w != w.strip()]
        if bad or len(set(v)) != len(v):
            raise ValueError(f"non_secret_words must be unique, lower-case, non-empty, trimmed: {bad or 'duplicates'}")
        return v

    @field_validator("pattern_lint_allow")
    @classmethod
    def _allow_needs_reason(cls, v: dict[str, str]) -> dict[str, str]:
        empty = [k for k, why in v.items() if not str(why).strip()]
        if empty:
            raise ValueError(f"pattern_lint_allow entries need a reason: {empty}")
        if len({str(w) for w in v.values()}) != len(v):
            raise ValueError("pattern_lint_allow has copied reasons: each entry needs its own verified reason (BM-178)")
        return v
    default_masking_strategy: str = "redact"
    language: str = "auto"
    enabled_policies: list[str] = []
    no_multiline_entity_ids: list[str] = []


class Config:
    def __init__(self, **overrides: Any) -> None:
        def _s(key: str, env: str, default: str) -> str:
            return str(overrides[key]) if key in overrides else os.getenv(env, default)

        def _i(key: str, env: str, default: int) -> int:
            return int(overrides[key]) if key in overrides else int(os.getenv(env, str(default)))

        def _f(key: str, env: str, default: float) -> float:
            return float(overrides[key]) if key in overrides else float(os.getenv(env, str(default)))

        # ── Model ───────────────────────────────────────────────────────────
        self.gliner_model_name       = _s("gliner_model_name", "GLINER_MODEL_NAME", "urchade/gliner_large-v2.1")
        self.fine_tuned_model_path   = _s("fine_tuned_model_path", "FINE_TUNED_MODEL_PATH", "")
        self.gliner_threshold        = _f("gliner_threshold", "GLINER_THRESHOLD", 0.35)
        self.gliner_max_chunk_chars  = _i("gliner_max_chunk_chars", "GLINER_MAX_CHUNK_CHARS", 1200)
        self.gliner_chunk_overlap_chars = _i("gliner_chunk_overlap_chars", "GLINER_CHUNK_OVERLAP_CHARS", 100)
        # BM-191: when a request selects entities, give GLiNER only their labels. Off by default: fewer labels change every score (measure on validation_v5 first).
        self.ner_label_subset = _s("ner_label_subset", "NER_LABEL_SUBSET", "0").strip().lower() in ("1", "true", "yes", "on")

        # ── Label resolver (BM-185): a second GLiNER pass that fixes a span's LABEL (never its position, never drops a mask) ──
        # Off by default: with it off nothing changes from production. The look-alike map is a per-model data file (data/label_candidates/<profile>.json).
        self.label_resolver_enabled = _s("label_resolver_enabled", "LABEL_RESOLVER_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")
        self.label_resolver_candidates_path = _s("label_resolver_candidates_path", "LABEL_RESOLVER_CANDIDATES_PATH", "")
        self.label_resolver_window_chars = _i("label_resolver_window_chars", "LABEL_RESOLVER_WINDOW_CHARS", 120)   # context each side of the span
        self.label_resolver_margin = _f("label_resolver_margin", "LABEL_RESOLVER_MARGIN", 0.1)                     # new label must beat the current one by this score
        self.label_resolver_min_score = _f("label_resolver_min_score", "LABEL_RESOLVER_MIN_SCORE", 0.01)           # floor passed to the model so scores can be compared
        self.label_resolver_max_spans = _i("label_resolver_max_spans", "LABEL_RESOLVER_MAX_SPANS", 2000)           # per request; the rest keep their labels
        self.label_resolver_batch_size = _i("label_resolver_batch_size", "LABEL_RESOLVER_BATCH_SIZE", 16)
        self.label_resolver_timeout_s = _f("label_resolver_timeout_s", "LABEL_RESOLVER_TIMEOUT_S", 30.0)           # on timeout every label is kept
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
        # A pattern slower than this on one request is logged as a WARNING (request id, entity id, pattern index) and counted in /health.
        # Reporting only: no pattern is ever skipped or stopped because of it.
        self.pattern_slow_warn_ms = _i("pattern_slow_warn_ms", "PATTERN_SLOW_WARN_MS", 200)
        # How many of the slowest patterns `stats.pattern_ms_top` lists per request.
        self.pattern_stats_top_n = _i("pattern_stats_top_n", "PATTERN_STATS_TOP_N", 5)

        # ── Entity config ───────────────────────────────────────────────────
        self.entities_config_path = Path(
            _s("entities_config_path", "ENTITIES_CONFIG_PATH", str(DEFAULT_ENTITIES_CONFIG))
        )

        # ── Masking ─────────────────────────────────────────────────────────
        self.faker_seed      = _i("faker_seed", "FAKER_SEED", 42)
        # How a redacted value looks. str.format syntax with {label} and {n}; literal braces are doubled. "" keeps each entity's own `format` ("[PERSON 1]").
        self.mask_token_style = _s("mask_token_style", "MASK_TOKEN_STYLE", "{{{label}:{n}}}")
        self.encryption_key  = _s("encryption_key", "ENCRYPTION_KEY", PLACEHOLDER_ENCRYPTION_KEY)

        # ── Server ──────────────────────────────────────────────────────────
        self.log_level            = _s("log_level", "LOG_LEVEL", "INFO")
        self.max_text_chars       = _i("max_text_chars", "MAX_TEXT_CHARS", 500_000)
        # Longest `entity_ids` list /mask accepts (BM-191); over it the request is refused with 422. There are 141 entities, so the default is generous.
        self.entity_ids_max       = _i("entity_ids_max", "ENTITY_IDS_MAX", 1000)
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

        try:
            self._global_config = GlobalConfig(**data.get("global", {}))
        except Exception as exc:       # extra="forbid": a stale or misspelled key stops the start (BM-154)
            raise ConfigValidationError(f"Invalid 'global' section in {path}: {exc}") from exc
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

        for e in entities:
            missing = [i for i in e.relabel_from if i not in ids]
            if missing:
                raise ConfigValidationError(f"Entity '{e.id}': relabel_from {missing} must be enabled entities in the active list")

        try:
            validate_style(self._settings.mask_token_style)
        except ValueError as exc:
            raise ConfigValidationError(str(exc)) from exc

        self._lint_patterns(entities)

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

    def _lint_patterns(self, entities: list[EntityConfig]) -> None:
        """Fail fast (BM-149): a pattern that can take more than linear time, or an allow-list entry that no longer applies, stops the start."""
        g = self._global_config
        problems: list[str] = []
        flagged: set[str] = set()
        reviewed_seen: set[str] = set()
        for e in entities:
            for i, spec in enumerate(e.patterns):
                key = f"{e.id}#{i}"
                issues = lint_regex(spec.regex, g.pattern_max_width, g.pattern_nested_product_max)
                if key not in g.pattern_ambiguity_reviewed and key not in g.pattern_lint_allow:
                    issues += lint_strict(spec.regex)
                nested = [m for m in issues if m.code == "nested"]
                if key in g.pattern_lint_allow:
                    issues = [m for m in issues if m not in nested]       # only the nested-repeat finding can be allowed
                    if nested:
                        flagged.add(key)
                if key in g.pattern_ambiguity_reviewed:
                    reviewed_seen.add(key)
                problems += [f"{key}: {m}" for m in issues]
        stale = sorted(k for k in g.pattern_lint_allow if k not in flagged and k.split("#")[0] in {e.id for e in entities})
        problems += [f"{k}: listed in global.pattern_lint_allow but the pattern no longer exists" for k in stale]
        ids_now = {e.id for e in entities}
        gone = sorted(k for k in g.pattern_ambiguity_reviewed if k.split("#")[0] in ids_now and k not in reviewed_seen)
        problems += [f"{k}: listed in global.pattern_ambiguity_reviewed but the pattern no longer exists" for k in gone]
        if problems:
            shown = "; ".join(problems[:10]) + (f" (+{len(problems) - 10} more)" if len(problems) > 10 else "")
            raise ConfigValidationError(f"{len(problems)} regex pattern problem(s) in {self._settings.entities_config_path}: {shown}")

    @property
    def global_config(self) -> GlobalConfig:
        return self._global_config

    @property
    def entities(self) -> list[EntityConfig]:
        return self._entities

    @property
    def entities_by_id(self) -> dict[str, EntityConfig]:
        return {e.id: e for e in self._entities}

    def detection_ids(self, selected: Optional[frozenset[str]]) -> Optional[frozenset[str]]:
        """Entities the detectors must run for when a request selects `selected` (BM-191): the selection plus the entities whose spans can become a
        selected one (fallback_entity, relabel_from). None = no selection = everything. Pure function of the loaded config."""
        if selected is None:
            return None
        by_id = self.entities_by_id
        helpers = {e.id for e in by_id.values() if e.fallback_entity in selected}
        helpers.update(src for i in selected if i in by_id for src in by_id[i].relabel_from)
        return frozenset(selected) | helpers

    @property
    def presidio_entity_map(self) -> dict[str, str]:
        return {e.presidio_type: e.id for e in self._entities if e.presidio_type}

    @property
    def gliner_label_to_entity_id(self) -> dict[str, str]:
        return {(e.gliner_label or e.display_name): e.id for e in self._entities}

    def gliner_threshold_for(self, entity_id: str) -> float:
        entity = self.entities_by_id.get(entity_id)
        if entity and entity.gliner_threshold is not None:
            return entity.gliner_threshold
        return self._settings.gliner_threshold

    @property
    def gliner_floor(self) -> float:
        return min([self._settings.gliner_threshold]
                   + [e.gliner_threshold for e in self._entities if e.gliner_threshold is not None])
