"""Pure value validators used as evidence by the span merger."""
from __future__ import annotations

import re
from pathlib import Path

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
    digits = [int(c) for c in v if c.isdigit()]
    n = len(digits)
    if n >= 7 and (len(set(digits)) == 1 or {(b - a) % 10 for a, b in zip(digits, digits[1:])} in ({1}, {9})):
        return False          # placeholder: one repeated digit, or an unbroken run counting up or down (1234567890, 9876543210)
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


def phone_chars(v: str) -> bool:
    """Numeric enough to be a phone number: at least 6 digits and no more letters than digits. Looser than phone_shape on purpose (a model-found
    13-digit number stays masked); it only rejects text such as 'ihkjbnmuhy8upo' (1 digit in 14 characters)."""
    digits = sum(c.isdigit() for c in v)
    return digits >= 6 and digits >= sum(c.isalpha() for c in v)


def has_digit(v: str) -> bool:
    """An identifier made of digits and letters has at least one digit; a place name or a plain word (\'India\') has none."""
    return any(c.isdigit() for c in v)


_EXPIRY = re.compile(r"(0?[1-9]|1[0-2])\s*[/.\-]\s*(\d{2}|\d{4})")


def card_expiry_shape(v: str) -> bool:
    """A card expiry is a month and a year only (09/27, 11/2028): no day number, month 1 to 12. A full date such as 15/08/1995 or 2026-12-20 is not one."""
    return _EXPIRY.fullmatch(v.strip()) is not None


def cpf(v: str) -> bool:
    """Brazilian CPF: 11 digits, not all the same, and both mod-11 check digits are right (a random 11-digit number passes about 1 time in 100)."""
    d = re.sub(r"\D", "", v)
    if len(d) != 11 or len(set(d)) == 1:
        return False
    first = (sum(int(d[i]) * (10 - i) for i in range(9)) * 10 % 11) % 10
    second = (sum(int(d[i]) * (11 - i) for i in range(10)) * 10 % 11) % 10
    return first == int(d[9]) and second == int(d[10])


def imei(v: str) -> bool:
    """IMEI: 15 digits (spaces or hyphens allowed between groups) and the Luhn check passes."""
    d = re.sub(r"[ \-]", "", v)
    return len(d) == 15 and d.isdigit() and luhn(d)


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


_DATA = Path(__file__).resolve().parent.parent / "data"


def _code_list(name: str) -> frozenset:
    lines = (_DATA / name).read_text(encoding="utf-8").splitlines()      # a missing list stops the start with a clear error
    return frozenset(l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#"))


_ISO4217 = ISO4217_CODES = _code_list("iso4217_codes.txt")
_ISO4217_AMBIGUOUS = ISO4217_AMBIGUOUS = _code_list("iso4217_ambiguous.txt")      # also used by the training-data generator
_CODE_FIRST = re.compile(r"([A-Za-z]{3})\s+(\S.*)", re.S)
_CODE_LAST = re.compile(r"(\S.*?)\s+([A-Za-z]{3})", re.S)
_MONEY_LIKE = re.compile(r"\d[,.'\u2019\u00a0 ]\d{3}(?!\d)|[.,]\d{2}$")


def currency_amount(v: str) -> bool:
    """A value that carries a three-letter code must carry a real ISO 4217 code in capitals; a code that is also an
    ordinary word (ALL, TOP, TRY, PHP ...) needs a money-like number next to it. Symbol forms and bare amounts pass."""
    v = v.strip()
    m = _CODE_FIRST.fullmatch(v)
    code, amount = (m.group(1), m.group(2)) if m else (None, None)
    if m is None:
        m = _CODE_LAST.fullmatch(v)
        if m is None:
            return True
        amount, code = m.group(1), m.group(2)
    if code not in _ISO4217:
        return False
    return code not in _ISO4217_AMBIGUOUS or bool(_MONEY_LIKE.search(amount))


def iban(v: str) -> bool:
    """ISO 13616 IBAN: country letters, two check digits, up to 30 letters/digits; moving the first four to the end and reading letters as
    10..35 gives a number whose remainder mod 97 is 1."""
    c = "".join(v.split()).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", c):
        return False
    return int("".join(str(int(ch, 36)) for ch in c[4:] + c[:4])) % 97 == 1


def ip(v: str) -> bool:
    """An IPv4 or IPv6 address the standard library accepts (each IPv4 part 0..255)."""
    import ipaddress
    try:
        ipaddress.ip_address(v.strip())
        return True
    except ValueError:
        return False


def cnpj(v: str) -> bool:
    """Brazilian CNPJ: 14 digits, not all the same, and both mod-11 check digits right."""
    d = [int(c) for c in v if c.isdigit()]
    if len(d) != 14 or len(set(d)) == 1:
        return False
    for n in (12, 13):
        w = [(n - 1 - i) % 8 + 2 for i in range(n)]
        r = sum(a * b for a, b in zip(d, w)) % 11
        if d[n] != (0 if r < 2 else 11 - r):
            return False
    return True


def dea(v: str) -> bool:
    """US DEA registration number: two letters and seven digits; (d1 + d3 + d5) + 2 * (d2 + d4 + d6) ends in d7. A random value passes 1 time in 10."""
    c = v.strip().upper()
    if not re.fullmatch(r"[A-Z]{2}\d{7}", c):
        return False
    d = [int(x) for x in c[2:]]
    return (d[0] + d[2] + d[4] + 2 * (d[1] + d[3] + d[5])) % 10 == d[6]


VALIDATORS = {"dea": dea, "iban": iban, "ip": ip, "cnpj": cnpj, "email": email, "luhn": luhn, "phone": phone, "phone_shape": phone_shape, "phone_chars": phone_chars, "aba": aba, "vin": vin, "ssn_shape": ssn_shape, "proper_name_shape": proper_name_shape, "ssn": ssn,
              "mrn": mrn, "case_number": case_number, "has_digit": has_digit, "card_expiry_shape": card_expiry_shape, "cpf": cpf, "imei": imei, "currency_amount": currency_amount}
