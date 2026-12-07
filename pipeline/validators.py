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


def ssn(v: str) -> bool:
    return bool(_SSN.fullmatch(v.strip()))


def mrn(v: str) -> bool:
    v = v.strip()
    return (bool(_MRN.fullmatch(v)) and any(c.isdigit() for c in v)
            and not any(p.fullmatch(v) for p in _NOT_MRN))


def case_number(v: str) -> bool:
    return any(p.fullmatch(v.strip()) for p in _CASE)


VALIDATORS = {"email": email, "luhn": luhn, "phone": phone, "ssn": ssn,
              "mrn": mrn, "case_number": case_number}
