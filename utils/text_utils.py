from __future__ import annotations

import re
import unicodedata


# ── Encoding & character normalization ────────────────────────────────────────

def normalize_encoding(text: str) -> str:
    """Normalize encoding artifacts common in medical documents and copy-paste sources."""
    # Null bytes
    text = text.replace("\x00", "")
    # Windows / old-Mac line endings → Unix
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Non-breaking space, zero-width space, soft hyphen
    text = text.replace("\xa0", " ").replace("​", "").replace("­", "")
    # Smart quotes → standard ASCII quotes
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    # Em/en dash → hyphen (preserves SSN-style numbers like 078-05-1120)
    text = text.replace("–", "-").replace("—", "-")
    # Ellipsis character → three dots
    text = text.replace("…", "...")
    # Unicode canonical decomposition → composed form
    return unicodedata.normalize("NFC", text)


def normalize_whitespace(text: str) -> str:
    """Collapse multi-space runs, normalize excessive blank lines, strip edges."""
    # Multiple spaces/tabs on a line → single space (preserve newlines)
    text = re.sub(r"[ \t]+", " ", text)
    # 3+ consecutive blank lines → exactly 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Trailing space on each line
    text = re.sub(r" +\n", "\n", text)
    return text.strip()


# Characters clean-up maps to another character, and characters it deletes (see normalize_encoding).
_EQUIV = {"-": "-\u2013\u2014", '"': '"\u201c\u201d', "'": "'\u2018\u2019", " ": " \t\u00a0"}
_DELETED = "[\u200b\u00ad\x00\r]*"


def original_span(raw: str, cleaned: str, start: int, end: int) -> tuple[int, int] | None:
    """Where cleaned[start:end] is in the caller's own text. Clean-up changes dashes, quotes and spaces, so the n-th occurrence of the
    value in the cleaned text is matched to the n-th occurrence in the raw text that cleans to the same value. None when no such raw
    text exists (markup removed inside the value). Linear time: the pattern is literal characters and single classes."""
    value = cleaned[start:end]
    if not value:
        return None
    if raw == cleaned:
        return start, end
    nth = sum(1 for _ in re.finditer(re.escape(value), cleaned[:start]))
    if value in raw and raw.count(value) == cleaned.count(value):
        rx = re.compile(re.escape(value))
    else:
        parts = ["[ \t\u00a0]+" if ch == " " else "[" + re.escape(_EQUIV.get(ch, ch)) + "]" for ch in value]
        rx = re.compile(_DELETED.join(parts))
    for k, m in enumerate(rx.finditer(raw)):
        if k == nth:
            return (m.start(), m.end()) if normalize_whitespace(normalize_encoding(m.group(0))) == value else None
    return None


def original_value(raw: str, cleaned: str, start: int, end: int) -> str:
    """The caller's own text for cleaned[start:end] (see original_span); the cleaned value when it cannot be placed."""
    pos = original_span(raw, cleaned, start, end)
    return raw[pos[0]:pos[1]] if pos else cleaned[start:end]


# ── Format detection ──────────────────────────────────────────────────────────

def detect_format(text: str) -> str:
    """Detect high-level text format: json | xml | csv | plain."""
    stripped = text.strip()

    # JSON
    if stripped.startswith(("{", "[")):
        try:
            import json
            json.loads(stripped)
            return "json"
        except (ValueError, Exception):
            pass

    # XML / HTML
    if stripped.startswith("<?xml") or re.match(r"^<[A-Za-z!]", stripped):
        return "xml"

    # CSV — requires consistent column count across at least 3 data rows
    if "\n" in stripped:
        lines = [ln for ln in stripped.splitlines() if ln.strip()]
        if len(lines) >= 3:
            first_count = len(lines[0].split(","))
            if first_count >= 2 and all(
                len(ln.split(",")) == first_count for ln in lines[:5]
            ):
                return "csv"

    return "plain"


# ── Content stripping ─────────────────────────────────────────────────────────

# A real tag: name, optional attributes, `>`; or a comment/doctype. "<jdoe@x.com>", "<https://...>" and "<+1 415 ...>" are text, not tags.
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]{0,200})?/?>|<!--[^>]{0,200}>|<![A-Za-z][^<>]{0,200}>")
_NOT_A_TAG_RE = re.compile(r"<(?!/?[A-Za-z][A-Za-z0-9-]*(?:[\s/>])|!)")

def has_html(text: str) -> bool:
    return bool(_HTML_TAG_RE.search(text))


def strip_html(text: str) -> str:
    """Remove HTML tags and decode entities. Falls back to regex if bs4 unavailable."""
    if not has_html(text):
        return text
    try:
        from bs4 import BeautifulSoup
        # the parser would also swallow "<name@host>" as a tag: escape every "<" that does not open a real tag
        return BeautifulSoup(_NOT_A_TAG_RE.sub("&lt;", text), "html.parser").get_text(separator="\n")
    except ImportError:
        text = _HTML_TAG_RE.sub(" ", text)
        # Basic HTML entity decoding
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        text = text.replace("&nbsp;", " ").replace("&quot;", '"').replace("&#39;", "'")
        return text


def strip_markdown(text: str) -> str:
    """Remove common Markdown formatting, preserving the underlying text content."""
    # Fenced code blocks — keep content
    text = re.sub(r"```[^\n]*\n(.*?)```", r"\1", text, flags=re.DOTALL)
    # Inline code: `value` → value
    text = re.sub(r"`+(.+?)`+", r"\1", text)
    # Bold+italic: ***text***
    text = re.sub(r"\*{3}(.+?)\*{3}", r"\1", text, flags=re.DOTALL)
    # Bold: **text** or __text__
    text = re.sub(r"\*{2}(.+?)\*{2}", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"_{2}(.+?)_{2}", r"\1", text, flags=re.DOTALL)
    # ATX Headers: ## Title → Title
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Markdown links and images: [text](url) → text. Bounded, single-line patterns (unbounded
    # ones were quadratic) and skipped when no "](" exists.
    if "](" in text:
        text = re.sub(r"\[([^\]\n]{1,300})\]\([^)\n]{0,1000}\)", r"\1", text)
        text = re.sub(r"!\[([^\]\n]{0,300})\]\([^)\n]{0,1000}\)", r"\1", text)
    # Horizontal rules
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
    # Blockquotes: > text → text
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)
    return text


# ── Language detection ────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0  # langdetect is random by default: same text must give the same language
        return detect(text)
    except Exception:
        return "en"


# ── Text chunking ─────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[tuple[str, int]]:
    """Split text into overlapping chunks at whitespace. Returns (chunk, start_offset) pairs."""
    if len(text) <= max_chars:
        return [(text, 0)]

    chunks: list[tuple[str, int]] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        if end >= len(text):
            chunks.append((text[start:], start))
            break

        boundary = text.rfind(" ", start + max_chars // 2, end)
        if boundary == -1:
            boundary = end
        else:
            boundary += 1

        chunks.append((text[start:boundary], start))
        next_start = boundary - overlap_chars
        # Ensure we always advance to prevent an infinite loop when overlap >= progress
        start = max(next_start, start + 1)
        if start < 0:
            start = 0

    return chunks
