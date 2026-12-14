"""Pure value validators used as evidence by the span merger."""
from __future__ import annotations

import re

import phonenumbers

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_SSN = re.compile(r"(?!000|666|9\d\d)\d{3}([-\s./_]?)(?!00)\d{2}\1(?!0000)\d{4}")
_MRN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]{3,19}")
_NOT_MRN = [re.compile(p) for p in (
    r"\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}", r"\d{3}-\d{3}-\d{4}", r"\d{3}-\d{2}-\d{4}")]
_CASE = [re.compile(p) for p in (
    r"\d{1,2}:\d{2}-[A-Za-z]{2,4}-\d{3,6}(?:-[A-Za-z]{2,4})*",
    r"\d{2,4}-?[A-Z]{1,4}-?\d{2,8}",
    r"[A-Z]{2,6}-\d{3,}(?:-\d{1,6})*",
    r"\d{2,4}-\d{3,8}")]


def luhn(v: str) -> bool:
    d = [int(c) for c in v if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    return sum(x if i % 2 == 0 else (x * 2 - 9 if x > 4 else x * 2)
               for i, x in enumerate(reversed(d))) % 10 == 0


def email(v: str) -> bool:
    return bool(_EMAIL.fullmatch(v.strip()))


def phone(v: str) -> bool:
    try:
        return phonenumbers.is_valid_number(phonenumbers.parse(v, "US"))
    except phonenumbers.NumberParseException:
        return False


_EXTENSION = re.compile(r"\s*(?:x|ext\.?|extension)\s*\d{1,6}\s*$", re.IGNORECASE)


def phone_shape(v: str) -> bool:
    """Plausible SHAPE of a phone number, deliberately not its validity (a fake area code or a non-US number is still a
    phone number). An extension ("x123") is ignored. Digits: with a leading + 8-15; with a 00 international prefix
    10-17; otherwise 7-11. Rejects timestamps and ids."""
    v = _EXTENSION.sub("", v.strip())
    n = sum(c.isdigit() for c in v)
    if v.startswith("+"):
        return 8 <= n <= 15
    if v.startswith("00"):
        return 10 <= n <= 17
    return 7 <= n <= 11


_WORDS = re.compile(r"[^\W\d_]{2,}(?:[\s'.-]+[^\W\d_]{2,})+")


def proper_name_shape(v: str) -> bool:
    """True when the value looks like a name: a Title-case word (capital then lowercase), or two or more alphabetic words
    in any case ('JOHN SMITH', 'acme corp'); never with an underscore. False for acronyms, log levels and identifiers
    ('INFO', 'DEA', 'card_on_file')."""
    v = v.strip()
    return "_" not in v and (re.search(r"\b[A-Z][a-z]+", v) is not None or _WORDS.fullmatch(v) is not None)


def aba(v: str) -> bool:
    """US ABA routing number: nine digits and the 3-7-1 weighted checksum is a multiple of ten."""
    if not re.fullmatch(r"\d{9}", v.strip()):
        return False
    d = [int(c) for c in v.strip()]
    return (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])) % 10 == 0


_VIN_VALUES = {**{str(i): i for i in range(10)}, **dict(zip("ABCDEFGH", range(1, 9))), **dict(zip("JKLMN", range(1, 6))),
               "P": 7, "R": 9, **dict(zip("STUVWXYZ", range(2, 10)))}
_VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)


def vin(v: str) -> bool:
    """ISO 3779 / North American VIN: 17 characters without I, O, Q and a correct check digit in position 9."""
    v = v.strip().upper()
    if not re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", v):
        return False
    total = sum(_VIN_VALUES[c] * w for c, w in zip(v, _VIN_WEIGHTS)) % 11
    return v[8] == ("X" if total == 10 else str(total))


def ssn_shape(v: str) -> bool:
    """False only for exactly nine bare digits (no separators): without an SSN word nearby that is an order, account
    or routing number far more often than an SSN. Formatted values (NNN-NN-NNNN) and any other shape pass."""
    return re.fullmatch(r"\d{9}", v.strip()) is None


def ssn(v: str) -> bool:
    return bool(_SSN.fullmatch(v.strip()))


def mrn(v: str) -> bool:
    v = v.strip()
    return (bool(_MRN.fullmatch(v)) and any(c.isdigit() for c in v)
            and not any(p.fullmatch(v) for p in _NOT_MRN))


def case_number(v: str) -> bool:
    return any(p.fullmatch(v.strip()) for p in _CASE)


VALIDATORS = {"email": email, "luhn": luhn, "phone": phone, "phone_shape": phone_shape, "aba": aba, "vin": vin, "ssn_shape": ssn_shape, "proper_name_shape": proper_name_shape, "ssn": ssn,
              "mrn": mrn, "case_number": case_number}
