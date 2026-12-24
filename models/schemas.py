from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class MaskingStrategy(str, Enum):
    REDACT = "redact"
    SUBSTITUTE = "substitute"
    HASH = "hash"
    ENCRYPT = "encrypt"
    PARTIAL_REDACT = "partial_redact"


class DetectedSpan(BaseModel):
    text: str
    start: int
    end: int
    entity_id: str
    display_name: str
    confidence: float
    source: Literal["pattern", "ner"]
    context: str = ""
    # Width of the regex full match (including keyword anchor like
    # "Insurance Policy Number: "), used by the span merger as a
    # specificity tiebreaker so keyword-anchored patterns win over
    # bare-format patterns that happen to capture the same value.
    # NER spans set this to len(text) (no keyword context).
    # When 0, the merger falls back to the value-span length.
    match_length: int = 0
    # Which detector produced the span. "" = unknown (older callers). The merger uses it to tell whether
    # two spans are independent evidence (regex / presidio / gliner) and to explain a decision.
    detector: Literal["", "regex", "presidio", "gliner"] = ""
    # Distinct detectors (plus a context vote) behind this label on an overlapping span. Set by the merger, internal only.
    support: int = Field(default=0, exclude=True)


class MaskedSpan(BaseModel):
    original: str
    masked: str
    entity_id: str
    strategy: MaskingStrategy
    start: int
    end: int


class ProcessingStats(BaseModel):
    total_ms: float
    pattern_ms: float
    ner_ms: float
    local_ms: float = 0.0   # wall-clock of parallel pattern+NER phase
    spans_pattern: int
    spans_ner: int
    spans_total: int
    language: str
    ner_model: str = ""
    pattern_ms_top: list[dict] = []   # the 5 slowest regex patterns of this request: entity_id, pattern_index, ms


class PipelineOutput(BaseModel):
    original_text: str
    cleaned_text: str = ""     # the text that was masked; span offsets are on this text
    masked_text: str
    detected_spans: list[DetectedSpan]
    masked_spans: list[MaskedSpan]
    stats: ProcessingStats


class PreprocessedText(BaseModel):
    text: str
    language: str
    format: Literal["plain", "json", "csv", "xml"]
    original_length: int
