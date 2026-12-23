"""Checksum and format checks for the values a regex can prove. Each takes the value and says whether it can be that kind."""
from __future__ import annotations

import ipaddress
import re

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


def email(v: str) -> bool:
    return bool(_EMAIL.fullmatch(v.strip()))


def luhn(v: str) -> bool:
    d = [int(c) for c in v if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    return sum(x if i % 2 == 0 else (x * 2 - 9 if x > 4 else x * 2)
               for i, x in enumerate(reversed(d))) % 10 == 0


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


def iban(v: str) -> bool:
    """ISO 13616 IBAN: country letters, two check digits, up to 30 letters/digits; moving the first four to the end and reading letters as
    10..35 gives a number whose remainder mod 97 is 1."""
    c = "".join(v.split()).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", c):
        return False
    return int("".join(str(int(ch, 36)) for ch in c[4:] + c[:4])) % 97 == 1


def ip(v: str) -> bool:
    """An IPv4 or IPv6 address the standard library accepts (each IPv4 part 0..255)."""
    try:
        ipaddress.ip_address(v.strip())
        return True
    except ValueError:
        return False


def cpf(v: str) -> bool:
    """Brazilian CPF: 11 digits, not all the same, and both mod-11 check digits are right (a random 11-digit number passes about 1 time in 100)."""
    d = re.sub(r"\D", "", v)
    if len(d) != 11 or len(set(d)) == 1:
        return False
    first = (sum(int(d[i]) * (10 - i) for i in range(9)) * 10 % 11) % 10
    second = (sum(int(d[i]) * (11 - i) for i in range(10)) * 10 % 11) % 10
    return first == int(d[9]) and second == int(d[10])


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


VALIDATORS = {"email": email, "luhn": luhn, "imei": imei, "aba": aba, "vin": vin, "iban": iban, "ip": ip, "cpf": cpf, "cnpj": cnpj, "dea": dea}
