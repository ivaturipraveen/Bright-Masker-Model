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
from utils.pattern_lint import lint_regex, lint_strict, pattern_digest

load_dotenv()

# Shipped in .env.example; encrypt-masked values would be guessable if it is ever used as a real key.
# Defaults are anchored to this file, not to the folder the program was started from.
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ENTITIES_CONFIG = REPO_ROOT / "entities_config.yaml"
DEFAULT_LABEL_CANDIDATES = REPO_ROOT / "data" / "label_candidates" / "urchade.json"   # the plain (urchade) setting; a model profile or LABEL_RESOLVER_CANDIDATES_PATH replaces it
DEFAULT_NER_THRESHOLDS = REPO_ROOT / "ner_thresholds.json"
DEFAULT_NER_LABEL_GROUPS = REPO_ROOT / "data" / "ner_label_groups.yaml"

PLACEHOLDER_ENCRYPTION_KEY = "change-this-to-a-random-secret-key-in-production"


class MaskingConfig(BaseModel):
    strategy: MaskingStrategy
    format: str


class EvidencePolicy(BaseModel):
    authority: Literal["pattern", "ner", "hybrid"] = "pattern"
    validator: Optional[str] = None            # a name in pipeline.validators.VALIDATORS (checked below)
    context: list[str] = []
    ner_min_score: Optional[float] = None
    # A regex value that fails this SHAPE check, with no keyword anchor and no context word, is a look-alike
    # (a timestamp is not a phone number) and is dropped. Opt-in per entity; model spans are never dropped.
    fit_validator: Optional[str] = None        # a name in pipeline.validators.VALIDATORS (checked below)

    @field_validator("validator", "fit_validator")
    @classmethod
    def _known_validator(cls, name: Optional[str]) -> Optional[str]:
        if name is None:
            return name
        from pipeline.validators import VALIDATORS      # the registry is the only list of names; imported late (pipeline imports config)
        if name not in VALIDATORS:
            raise ValueError(f"unknown validator '{name}'; known: {', '.join(sorted(VALIDATORS))}")
        return name


class PatternSpec(BaseModel):
    """One regex of an entity. In the yaml it is a plain string, or a mapping with per-pattern options.
    Group 1 (if any) is the masked value."""
    model_config = ConfigDict(extra="forbid")
    regex: str
    # Compile flag for THIS pattern; None = global.pattern_case. A pattern with upper-case-only classes ([A-Z]{2}, AL|AK|...)
    # needs `sensitive`, or the global IGNORECASE makes "in" a state and "number" an id (RC1).
    case: Optional[Literal["sensitive", "insensitive"]] = None
    # The captured value must contain a digit; a keyword + free-word value ("MEDICAL RECORD# number") is otherwise an id (RC2).
    needs_digit: bool = False
    # Like needs_digit but looser: the value must have ONE of these traits, i.e. look like a secret and not like a plain word.
    # digit: 0-9; symbol: a character that is not a letter or digit; inner_upper: a capital letter that is not the first character.
    needs_any: list[Literal["digit", "symbol", "inner_upper"]] = []
    # Leak-averse rule (R2-3): the value is masked UNLESS it is an English stop word (a, the, will, must...), the function words that follow a keyword in
    # prose. The list is spaCy's own, not one fitted to our data: passphrases such as "correcthorsebatterystaple" are plain words, so a shape rule
    # would leak them.
    skip_stop_words: bool = False
    # Longest value THIS pattern can capture when it is not the entity's (max_value_chars); see EntityConfig.max_value_chars.
    max_value_chars: Optional[int] = Field(default=None, ge=16)

    def value_ok(self, value: str, prose_punctuation: str = "", stop_words: frozenset = frozenset()) -> bool:
        """True when the captured value passes the pattern's value-shape requirements (none set = always).
        `symbol` ignores global.prose_punctuation (a full stop after "secure" is a sentence end, not a password symbol);
        `inner_upper` needs a lower-case letter too (BEFORE is an ALL-CAPS word, xXyY is a password)."""
        if self.needs_digit and not any(c.isdigit() for c in value):
            return False
        if self.skip_stop_words and value.lower().strip(prose_punctuation) in stop_words:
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
    # Model profiles (model_profiles.yaml) this entity exists in; empty = every profile. The NVIDIA additions say [nvidia] (one file).
    profiles: list[str] = []
    # A span of this entity never crosses a line break: it is cut at the newline before the merge (was global.no_multiline_entity_ids).
    single_line: bool = False
    counter_group: Optional[str] = None
    evidence: Optional[EvidencePolicy] = None
    gliner_threshold: Optional[float] = None
    # Longest value (characters) the entity's regexes can capture; the repeats in `patterns` are bounded to it. Unset = global.default_max_value_chars.
    # A captured value that reaches it may have been cut, so the pattern layer logs an ERROR and counts it (/health bound_hit_total).
    max_value_chars: Optional[int] = Field(default=None, ge=16)
    # A model-found span of this entity is only believed when one of these whole words is near it; otherwise it
    # is relabelled to `fallback_entity` (never dropped, so the value is still masked). Near words also count as a vote.
    requires_context: list[str] = []
    fallback_entity: Optional[str] = None
    # Bucket A of the proposed design (MASK_DESIGN=proposed): the value is proven by its regex plus a checksum or a strict structure, so its
    # regex runs and its edges are final. Every other entity is left to the model in that design.
    proof: bool = False
    # Checksum for a bucket A value in the proposed design when `evidence.validator` is not set (a name in VALIDATORS); a failing value is vetoed.
    proof_check: Optional[str] = None
    # Proof by shape instead of a checksum: a bucket A value is proven only when it matches this regex as a whole.
    proof_match: Optional[str] = None
    # A value the MODEL found that fails its proof keeps this label when it matches this regex as a whole (a card number with a mistyped digit
    # is still a card number). It is then an ordinary model answer, not a proven one. A regex value that fails is always dropped.
    failed_check_keeps: Optional[str] = None
    # Entities whose spans may be relabelled INTO this one after detection (the order-id rule turns a card-looking number into this entity). A request that
    # selects this entity must therefore also run those detectors; AppConfig.detection_ids adds them.
    relabel_from: list[str] = []
    # Model profiles in which this entity is searched only when a request names it. For a label that describes the same words as another one
    # (person_name against first_name / last_name): asked together they compete, and one name comes back under both. Never list a profile that
    # has no other label for these words: they would stay visible.
    on_request_only: list[str] = []
    # Whole words that, near a value, are independent evidence FOR this entity (+1 support, any detector). Used where
    # one value is proposed under many labels by the same regex (P4) and the value alone says nothing about the label.
    vote_context: list[str] = []
    # Detectors whose span of this entity is dropped when no OTHER detector proposes the same entity on an overlapping
    # span (e.g. Presidio's spaCy model alone is wrong for organization_name 312 times in 321).
    distrust_alone: list[Literal["regex", "presidio", "gliner"]] = []
    # ...unless the value still has this shape (a person's name tagged as an organization may be its only cover).
    distrust_unless: Optional[str] = None                 # a name in pipeline.validators.VALIDATORS (checked at load)

    @field_validator("distrust_unless", "proof_check")
    @classmethod
    def _known_validator(cls, v, info):
        from pipeline.validators import VALIDATORS            # imported here: pipeline imports config
        if v is not None and v not in VALIDATORS:
            raise ValueError(f"{info.field_name} '{v}' is not a validator (known: {sorted(VALIDATORS)})")
        return v

    @field_validator("proof_match", "failed_check_keeps")
    @classmethod
    def _compiles(cls, v, info):
        try:
            re.compile(v or "")
        except re.error as e:
            raise ValueError(f"{info.field_name} is not a valid regex: {e}") from e
        return v

    # A MODEL span of this entity whose whole text is "<determiner> <role word>" ("the applicant") is a role, not a name, and is
    # dropped. A role followed by a real name keeps the name. Both lists are data; matching is whole-phrase,
    # case-insensitive, with an optional plural / possessive ending.
    deny_role_words: list[str] = []
    # Leading whole words that are NOT part of the value (policy: "Dr." is not part of a name). Cut from the front of any span of this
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
    # Startup lint of every regex (utils/pattern_lint.py): every repeat bounded and the widest match <= pattern_max_width.
    # Pattern API check (app.py): a client pattern must have every repeat bounded, be at most pattern_max_width wide and have nested repeats whose counts
    # multiply to at most pattern_nested_product_max. Shipped patterns are judged by the timing gate in tests/unit/test_pattern_linear_time.py.
    pattern_max_width: int = 65536
    pattern_nested_product_max: int = Field(default=1024, ge=1)
    prose_punctuation: str = ".,;:-'"      # characters that do not count as a `symbol` for PatternSpec.needs_any
    default_max_value_chars: int = Field(default=256, ge=16)         # max_value_chars of an entity that sets none
    default_masking_strategy: str = "redact"
    language: str = "auto"
    enabled_policies: list[str] = []
    # Proposed design: a model value whose label fails that label's check and gets no other label when the model is asked again is masked
    # as this entity (never left visible). Must be an enabled entity.
    failed_check_fallback_entity: Optional[str] = None


MASK_DESIGNS = ("current", "proposed")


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
        # when a request selects entities, give GLiNER only their labels (NER_LABEL_SUBSET=0 turns it off: every label, whatever is selected).
        # Which pipeline runs: "current" (regex + Presidio + model, rule-based merge) or "proposed" (bucket A regex + model, evidence merge).
        self.mask_design = _s("mask_design", "MASK_DESIGN", "current").strip().lower()
        # Proposed design: characters of text on each side of a leftover piece when the model re-scores it, and the shortest found value
        # whose other mentions are masked too.
        self.leftover_context_chars = _i("leftover_context_chars", "LEFTOVER_CONTEXT_CHARS", 60)
        self.repeat_min_chars = _i("repeat_min_chars", "REPEAT_MIN_CHARS", 3)
        self.ner_label_subset = _s("ner_label_subset", "NER_LABEL_SUBSET", "1").strip().lower() in ("1", "true", "yes", "on")

        # ── Label resolver: a second GLiNER pass that fixes a span's LABEL (never its position, never drops a mask) ──
        # Off by default (LABEL_RESOLVER_ENABLED=1 turns it on). The look-alike map is a per-model data file (data/label_candidates/<profile>.json).
        self.label_resolver_enabled = _s("label_resolver_enabled", "LABEL_RESOLVER_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")
        self.label_resolver_candidates_path = _s("label_resolver_candidates_path", "LABEL_RESOLVER_CANDIDATES_PATH", str(DEFAULT_LABEL_CANDIDATES))
        self.label_resolver_window_chars = _i("label_resolver_window_chars", "LABEL_RESOLVER_WINDOW_CHARS", 120)   # context each side of the span
        self.label_resolver_margin = _f("label_resolver_margin", "LABEL_RESOLVER_MARGIN", 0.1)                     # new label must beat the current one by this score
        self.label_resolver_min_score = _f("label_resolver_min_score", "LABEL_RESOLVER_MIN_SCORE", 0.01)           # floor passed to the model so scores can be compared
        self.label_resolver_max_spans = _i("label_resolver_max_spans", "LABEL_RESOLVER_MAX_SPANS", 2000)           # per request; the rest keep their labels
        self.label_resolver_batch_size = _i("label_resolver_batch_size", "LABEL_RESOLVER_BATCH_SIZE", 16)
        self.label_resolver_timeout_s = _f("label_resolver_timeout_s", "LABEL_RESOLVER_TIMEOUT_S", 30.0)           # on timeout every label is kept
        # Max GLiNER chunk calls running at once across ALL requests.
        self.ner_label_groups_path   = _s("ner_label_groups_path", "NER_LABEL_GROUPS_PATH", str(DEFAULT_NER_LABEL_GROUPS))   # entity ids per GLiNER call (CPU/MPS)
        self.ner_single_call         = bool(overrides.get("ner_single_call", False))    # all labels in one call on CPU/MPS too; set per model in model_profiles.yaml
        self.ner_max_concurrency     = _i("ner_max_concurrency", "NER_MAX_CONCURRENCY", 4)

        self.ner_thresholds_path     = _s("ner_thresholds_path", "NER_THRESHOLDS_PATH",
                                          str(DEFAULT_NER_THRESHOLDS))

        # ── Pattern layer ───────────────────────────────────────────────────
        self.spacy_model_name   = "en_core_web_lg"
        self.presidio_min_score = _f("presidio_min_score", "PRESIDIO_MIN_SCORE", 0.6)
        self.presidio_nlp_engine = "spacy"
        # Presidio recognizers whose result comes from an NLP model (not a pattern or checksum): their
        # spans are source="ner", so they compete with GLiNER on confidence instead of beating it as "pattern".
        # Empty (legacy) by default: with GLiNER's saturated scores, "ner" lowered validation_v2 recall;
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

        # The model profile whose entities load (an entity with `profiles: [..]` exists only in those). Empty = the profile-less entities only (the default
        # profile, urchade). model_profile.activate() sets it from MODEL_PROFILE / model_profiles.yaml; there is no name written here.
        self.model_profile = _s("model_profile", "ENTITIES_MODEL_PROFILE", "")

        # Generated by scripts/review_patterns.py (timing gate); patterns in it are exempt from the nested-repeat and ambiguity rules. Not edited by hand.
        self.pattern_review_path = Path(_s("pattern_review_path", "PATTERN_REVIEW_PATH", str(REPO_ROOT / "data" / "pattern_review.json")))

        # ── Masking ─────────────────────────────────────────────────────────
        self.faker_seed      = _i("faker_seed", "FAKER_SEED", 42)
        # How a redacted value looks. str.format syntax with {label} and {n}; literal braces are doubled. "" keeps each entity's own `format` ("[PERSON 1]").
        self.mask_token_style = _s("mask_token_style", "MASK_TOKEN_STYLE", "{{{label}:{n}}}")
        self.encryption_key  = _s("encryption_key", "ENCRYPTION_KEY", PLACEHOLDER_ENCRYPTION_KEY)

        # ── Server ──────────────────────────────────────────────────────────
        self.log_level            = _s("log_level", "LOG_LEVEL", "INFO")
        self.max_text_chars       = _i("max_text_chars", "MAX_TEXT_CHARS", 500_000)
        # Longest `entity_ids` list /mask accepts; over it the request is refused with 422. There are 141 entities, so the default is generous.
        self.entity_ids_max       = _i("entity_ids_max", "ENTITY_IDS_MAX", 1000)
        self.batch_max_concurrency = _i("batch_max_concurrency", "BATCH_MAX_CONCURRENCY", 4)
        # Max /mask requests in flight (processing + waiting); over it the service answers 429. 0 = unlimited.
        self.mask_max_inflight = _i("mask_max_inflight", "MASK_MAX_INFLIGHT", 0)
        # Longest a /mask request may take before the service answers 503. 0 = no limit.
        self.mask_deadline_sec = _f("mask_deadline_sec", "MASK_DEADLINE_SEC", 60.0)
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
        if self._settings.mask_design not in MASK_DESIGNS:
            raise ConfigValidationError(f"MASK_DESIGN must be one of {', '.join(MASK_DESIGNS)}, got '{self._settings.mask_design}'")
        self._entities = self.load_entities()
        self._ner_label_groups = self._load_ner_label_groups()
        return self

    def load_entities(self) -> list[EntityConfig]:
        path = self._settings.entities_config_path
        if not path.exists():
            raise ConfigValidationError(f"entities_config.yaml not found at {path}")

        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)

        try:
            self._global_config = GlobalConfig(**data.get("global", {}))
        except Exception as exc:       # extra="forbid": a stale or misspelled key stops the start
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
            if entity.proof and not entity.patterns:
                raise ConfigValidationError(f"Entity '{entity.id}': proof needs at least one regex in patterns")
            if entity.profiles and self._settings.model_profile not in entity.profiles:
                continue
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

        fb = self._global_config.failed_check_fallback_entity          # used by the proposed design only
        if self._settings.mask_design == "proposed" and fb not in ids:
            raise ConfigValidationError(f"MASK_DESIGN=proposed needs global.failed_check_fallback_entity set to an enabled entity of this profile (got {fb!r})")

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

    def _load_ner_label_groups(self) -> list[list[str]]:
        path = Path(self._settings.ner_label_groups_path)
        try:
            groups = yaml.safe_load(path.read_text(encoding="utf-8"))["groups"]
        except Exception as exc:
            raise ConfigValidationError(f"NER label groups file {path} is missing or unreadable ({type(exc).__name__}: {exc})") from exc
        ids = [i for g in groups if isinstance(g, list) for i in g] if isinstance(groups, list) else []
        if (not isinstance(groups, list) or not groups or not all(isinstance(g, list) and g for g in groups)
                or not all(isinstance(i, str) for i in ids) or len(ids) != len(set(ids))):
            raise ConfigValidationError(f"NER label groups file {path}: `groups` must be a non-empty list of non-empty lists of distinct entity ids")
        return groups

    @property
    def ner_label_groups(self) -> list[list[str]]:
        """Entity ids per GLiNER call, in prompt order (data/ner_label_groups.yaml)."""
        return self._ner_label_groups

    def _reviewed_digests(self) -> frozenset[str]:
        path = Path(self._settings.pattern_review_path)
        if not path.exists():
            return frozenset()                                  # nothing reviewed: every pattern must pass the strict rules (fail closed)
        try:
            return frozenset(json.loads(path.read_text(encoding="utf-8"))["digests"])
        except Exception as exc:
            raise ConfigValidationError(f"pattern review record {path} is unreadable ({exc}); regenerate it with scripts/review_patterns.py") from exc

    def _lint_patterns(self, entities: list[EntityConfig]) -> None:
        """Fail fast: a pattern with an unbounded repeat, too wide a match, nested repeats multiplying past the limit or an ambiguous shape
        stops the start, unless the pattern is in the generated review record (its digest: text + case mode) because scripts/review_patterns.py timed it
        with the production regex engine and it passed. No list is kept by hand and no key is a position."""
        g = self._global_config
        reviewed = self._reviewed_digests()
        problems: list[str] = []
        for e in entities:
            for i, spec in enumerate(e.patterns):
                issues = lint_regex(spec.regex, g.pattern_max_width, g.pattern_nested_product_max)
                if pattern_digest(spec.regex, spec.case or g.pattern_case) in reviewed:
                    issues = [m for m in issues if m.code not in ("nested",)]
                else:
                    issues += lint_strict(spec.regex)
                problems += [f"{e.id}#{i}: {m}" for m in issues]
        if problems:
            shown = "; ".join(problems[:10]) + (f" (+{len(problems) - 10} more)" if len(problems) > 10 else "")
            raise ConfigValidationError(f"{len(problems)} regex pattern problem(s) in {self._settings.entities_config_path}: {shown}. "
                                        "A new or edited pattern must pass the strict rules, or be timed and recorded with scripts/review_patterns.py")

    @property
    def global_config(self) -> GlobalConfig:
        return self._global_config

    @property
    def entities(self) -> list[EntityConfig]:
        return self._entities

    @property
    def proof_ids(self) -> frozenset[str]:
        return frozenset(e.id for e in self._entities if e.proof)

    @property
    def single_line_ids(self) -> frozenset[str]:
        return frozenset(e.id for e in self._entities if e.single_line)

    @property
    def entities_by_id(self) -> dict[str, EntityConfig]:
        return {e.id: e for e in self._entities}

    @property
    def on_request_ids(self) -> frozenset[str]:
        return frozenset(e.id for e in self._entities if self._settings.model_profile in e.on_request_only)

    def detection_ids(self, selected: Optional[frozenset[str]]) -> Optional[frozenset[str]]:
        """Entities the detectors must run for when a request selects `selected`: the selection plus the entities whose spans can become a
        selected one (fallback_entity, relabel_from). None = no selection = everything except on_request_only entities. Pure function of the loaded config."""
        by_id = self.entities_by_id
        if selected is None:
            return frozenset(by_id) - self.on_request_ids if self.on_request_ids else None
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
