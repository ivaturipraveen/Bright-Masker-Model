from __future__ import annotations

import hashlib
import hmac
import re
import string
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faker import Faker


def _render(template: str, token_map: dict) -> str:
    class _SafeDict(dict):
        def __missing__(self, key: str) -> str:
            return f"{{{key}}}"

    return template.format_map(_SafeDict(token_map))


# Every entity format in entities_config.yaml is "[LABEL {n}]". The global MASK_TOKEN_STYLE (Python str.format syntax, literal braces doubled)
# re-renders those without touching the per-entity data; any other format (partial, hash, client-defined) is left exactly as written.
_CANONICAL = re.compile(r"^\[(?P<label>[^\[\]{}]+?) \{n\}\]$")
_N = "\x00N\x00"


def validate_style(style: str) -> None:
    """A style is empty (keep the entity formats) or uses exactly the fields {label} and {n}. Raises ValueError."""
    if not style:
        return
    try:
        fields = [f for _, f, _, _ in string.Formatter().parse(style) if f is not None]
    except ValueError as exc:
        raise ValueError(f"mask_token_style is not a valid format string: {exc}") from exc
    if sorted(fields) != ["label", "n"]:
        raise ValueError(f"mask_token_style must contain {{label}} and {{n}} once each and nothing else (got {fields})")


def restyle(template: str, style: str) -> str:
    m = _CANONICAL.match(template) if style else None
    if not m:
        return template
    out = style.format(label=m["label"].strip().replace(" ", "_"), n=_N)
    return out.replace("{", "{{").replace("}", "}}").replace(_N, "{n}")


def build_token_map(original: str, entity_id: str, faker: "Faker") -> dict:
    digest = hashlib.sha256(original.encode()).hexdigest()
    return {
        "label": entity_id.upper(),
        "hash8": digest[:8],
        "hash4": digest[:4],
        "last4": original[-4:] if len(original) >= 4 else original,
        "fake_name": faker.name(),
        "fake_address": faker.street_address(),
        "fake_city": faker.city(),
        "fake_company": faker.company(),
        "fake_email": faker.email(),
        "fake_phone": faker.phone_number(),
    }


def redact(original: str, format_template: str, token_map: dict) -> str:
    return _render(format_template, token_map)


def substitute(original: str, format_template: str, token_map: dict, faker: "Faker") -> str:
    return _render(format_template, token_map)


def hash_value(original: str, format_template: str, token_map: dict) -> str:
    digest = hashlib.sha256(original.encode()).hexdigest()
    enriched = {**token_map, "hash8": digest[:8], "hash4": digest[:4]}
    return _render(format_template, enriched)


def partial_redact(original: str, format_template: str, token_map: dict) -> str:
    last4 = original[-4:] if len(original) >= 4 else original
    enriched = {**token_map, "last4": last4}
    return _render(format_template, enriched)


def encrypt_deterministic(
    original: str,
    format_template: str,
    token_map: dict,
    key: bytes,
) -> str:
    mac = hmac.new(key, original.encode(), digestmod=hashlib.sha256).hexdigest()
    enriched = {**token_map, "encrypted": mac}
    return _render(format_template, enriched)
