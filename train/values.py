"""Value DSL: a pattern string with <token> parts expands to a synthetic value. Pools, formats and locales live in content/values.yaml; this file only
holds generic algorithms (character classes, checksums, dates, Faker calls), never an entity id.

Tokens (arguments after ':' , several arguments separated by ';'):
  <d:6> <d:6-9>      digits          <L> upper letters   <l> lower letters   <A> upper alnum   <a> lower alnum   <h> hex lower   <H> hex upper
  <m> mixed-case alnum   <b58> base58   <b64> base64url   <w> mixed-case letters   <dna> A/C/G/T   (count as for <d>)
  <num:100-9999>     integer         <pool:name>  one item of a pool (items are patterns too)       <ch:a|b|c>  inline choice
  <faker:method;loc1|loc2;single>    Faker call, optional locales, `single` = retry until one whitespace-free token
  <date:%Y-%m-%d;range>              date/time from a named range (days relative to the reference date, content/values.yaml date_ranges)
  <fn:name;args>     luhn / vin / aba / dea / npi / cpf / cnpj / luhn_hw15 / mod97_account / us_nine_digit / ein / eth / btc / mac / money / latlon
  <lt> <gt>          literal angle brackets
Complexity: O(len(pattern)) per value, recursion depth bounded."""
from __future__ import annotations

import datetime as dt
import random
import re
import string

TOKEN = re.compile(r"<([^<>]+)>")
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B64 = string.ascii_letters + string.digits + "-_"
_CLASSES = {"d": string.digits, "L": string.ascii_uppercase, "l": string.ascii_lowercase, "A": string.ascii_uppercase + string.digits,
            "a": string.ascii_lowercase + string.digits, "h": "0123456789abcdef", "H": "0123456789ABCDEF",
            "m": string.ascii_letters + string.digits, "b58": _B58, "b64": _B64, "w": string.ascii_letters, "dna": "ACGT"}
_MAX_DEPTH = 6


def luhn_complete(body: str) -> str:
    """Append the Luhn check digit to a digit string."""
    total = 0
    for i, ch in enumerate(reversed(body)):
        d = int(ch)
        if i % 2 == 0:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return body + str((10 - total % 10) % 10)


_VIN_MAP = {**{str(i): i for i in range(10)}, **dict(zip("ABCDEFGH", range(1, 9))), **dict(zip("JKLMN", range(1, 6))), "P": 7, "R": 9,
            **dict(zip("STUVWXYZ", range(2, 10)))}
_VIN_W = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)
_VIN_CHARS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"


def make_vin(rng: random.Random) -> str:
    body = [rng.choice(_VIN_CHARS) for _ in range(17)]
    body[8] = "0"
    r = sum(_VIN_MAP[c] * w for c, w in zip(body, _VIN_W)) % 11
    body[8] = "X" if r == 10 else str(r)
    return "".join(body)


def make_aba(rng: random.Random) -> str:
    d = [rng.randint(0, 9) for _ in range(8)]
    d[0] = rng.choice([0, 1, 2, 3])
    w = (3, 7, 1, 3, 7, 1, 3, 7)
    return "".join(map(str, d)) + str((-sum(a * b for a, b in zip(d, w))) % 10)


def make_dea(rng: random.Random) -> str:
    d = [rng.randint(0, 9) for _ in range(6)]
    chk = (d[0] + d[2] + d[4] + 2 * (d[1] + d[3] + d[5])) % 10
    return rng.choice("ABFGMPRX") + rng.choice(string.ascii_uppercase) + "".join(map(str, d)) + str(chk)


def make_npi(rng: random.Random) -> str:
    body = str(rng.choice([1, 2])) + "".join(rng.choice(string.digits) for _ in range(8))
    return body + luhn_complete("80840" + body)[-1]


def _cpf_digit(nums: list[int]) -> int:
    s = sum(n * w for n, w in zip(nums, range(len(nums) + 1, 1, -1))) * 10 % 11
    return 0 if s == 10 else s


def make_cpf(rng: random.Random, formatted: bool = True) -> str:
    n = [rng.randint(0, 9) for _ in range(9)]
    n.append(_cpf_digit(n))
    n.append(_cpf_digit(n))
    s = "".join(map(str, n))
    return f"{s[:3]}.{s[3:6]}.{s[6:9]}-{s[9:]}" if formatted else s


def make_cnpj(rng: random.Random, formatted: bool = True) -> str:
    n = [rng.randint(0, 9) for _ in range(8)] + [0, 0, 0, 1]
    for weights in ((5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2), (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)):
        r = sum(a * b for a, b in zip(n, weights)) % 11
        n.append(0 if r < 2 else 11 - r)
    s = "".join(map(str, n))
    return f"{s[:2]}.{s[2:5]}.{s[5:8]}/{s[8:12]}-{s[12:]}" if formatted else s


def make_ssn(rng: random.Random) -> str:
    a = rng.choice([x for x in range(1, 900) if x != 666])
    return f"{a:03d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"


from pipeline.validators import ISO4217_AMBIGUOUS, ISO4217_CODES  # noqa: E402  (checks.py puts the repo root on sys.path)

_PLAIN_CODES = sorted(ISO4217_CODES - ISO4217_AMBIGUOUS)
_WORD_CODES = sorted(ISO4217_AMBIGUOUS & ISO4217_CODES)


class Values:
    """Expands patterns. All randomness comes from the injected `rng` (same seed, same values)."""

    def __init__(self, rng: random.Random, pools: dict, date_ranges: dict, reference_date: dt.date, faker_locales: list[str],
                 iban_locales: dict[str, str] | None = None, faker_deny: list[str] | None = None):
        from faker import Faker
        self.rng, self.pools, self.ranges, self.ref = rng, pools, date_ranges, reference_date
        self.iban_locales = iban_locales or {}
        self.faker_deny = set(faker_deny or [])                     # 'method/locale' pairs whose Faker output depends on PYTHONHASHSEED (not reproducible)
        self._faker: dict[str, Faker] = {}
        self._seeded: set[str] = set()
        self._Faker, self._default_locales = Faker, faker_locales
        self.fns = {"luhn": self._luhn, "vin": lambda a: make_vin(self.rng), "aba": lambda a: make_aba(self.rng), "dea": lambda a: make_dea(self.rng),
                    "npi": lambda a: make_npi(self.rng), "cpf": lambda a: make_cpf(self.rng, a[:1] != ["raw"]), "cnpj": lambda a: make_cnpj(self.rng, a[:1] != ["raw"]),
                    "luhn_hw15": self._imei, "us_nine_digit": lambda a: make_ssn(self.rng),
                    "mod97_account": self._iban, "ein": lambda a: f"{self.rng.randint(10, 98)}-{self.rng.randint(0, 9999999):07d}",
                    "eth": lambda a: "0x" + "".join(self.rng.choice("0123456789abcdef") for _ in range(40)), "btc": self._btc,
                    "mac": self._mac, "money": self._money, "latlon": self._latlon}

    def faker(self, locale: str):
        if locale not in self._faker:
            self._faker[locale] = self._Faker(locale)
        if locale not in self._seeded:
            self._faker[locale].seed_instance(self.rng.getrandbits(32))
            self._seeded.add(locale)
        return self._faker[locale]

    def use(self, rng: random.Random) -> None:
        """Take all randomness from `rng` from now on, so a message's values do not depend on the messages before it."""
        self.rng, self._seeded = rng, set()

    def expand(self, pattern: str, depth: int = 0) -> str:
        if depth > _MAX_DEPTH:
            raise ValueError(f"pattern nests deeper than {_MAX_DEPTH}: {pattern!r}")
        return TOKEN.sub(lambda m: self._token(m.group(1), depth), pattern)

    def pool_item(self, name: str, depth: int = 0) -> str:
        items = self.pools[name]                                  # KeyError = a frame names a pool that does not exist: fail loudly
        return self.expand(self.rng.choice(items), depth + 1)

    def _count(self, arg: str) -> int:
        if not arg:
            return 1
        lo, _, hi = arg.partition("-")
        return self.rng.randint(int(lo), int(hi or lo))

    def _token(self, tok: str, depth: int) -> str:
        name, _, arg = tok.partition(":")
        r = self.rng
        if name in _CLASSES:
            return "".join(r.choice(_CLASSES[name]) for _ in range(self._count(arg)))
        if name == "num":
            lo, _, hi = arg.partition("-")
            return str(r.randint(int(lo), int(hi)))
        if name == "pool":
            return self.pool_item(arg, depth)
        if name == "ch":
            return self.expand(r.choice(arg.split("|")), depth + 1)
        if name == "lt":
            return "<"
        if name == "gt":
            return ">"
        if name == "date":
            return self._date(*(arg.split(";") + [""])[:2])
        if name == "faker":
            return self._fake(arg.split(";"))
        if name == "fn":
            fn, *args = arg.split(";")
            return self.fns[fn](args)
        raise ValueError(f"unknown value token <{tok}>")

    def _date(self, fmt: str, rng_name: str) -> str:
        lo, hi = self.ranges[rng_name]                            # days relative to the reference date
        base = dt.datetime.combine(self.ref, dt.time()) + dt.timedelta(days=self.rng.randint(lo, hi), seconds=self.rng.randint(0, 86399))
        return base.strftime(fmt)

    def _fake(self, a: list[str]) -> str:
        method = a[0]
        locales = a[1].split("|") if len(a) > 1 and a[1] else self._default_locales
        single = len(a) > 2 and a[2] == "single"
        for _ in range(20):
            loc = self.rng.choice(locales)
            if f"{method}/{loc}" in self.faker_deny:
                continue
            v = str(getattr(self.faker(loc), method)()).replace("\n", ", ")
            if not single or (v and not any(c.isspace() for c in v)):
                return v
        raise ValueError(f"faker {method} gave no single-token value for {locales}")

    def _luhn(self, a: list[str]) -> str:
        """args: length; prefixes (a|b); group (space | dash | none). Groups of 4 (4-6-5 for a 15-digit number)."""
        n = int(a[0]) if a else 16
        prefixes = a[1].split("|") if len(a) > 1 and a[1] else [""]
        p = self.rng.choice(prefixes)
        s = luhn_complete(p + "".join(self.rng.choice(string.digits) for _ in range(n - 1 - len(p))))
        sep = {"space": " ", "dash": "-"}.get(a[2] if len(a) > 2 else "", "")
        if not sep:
            return s
        cuts = (4, 10) if n == 15 else tuple(range(4, n, 4))
        return sep.join(s[i:j] for i, j in zip((0,) + cuts, cuts + (n,)))

    def _iban(self, a: list[str]) -> str:
        cc = self.rng.choice(a[0].split("|")) if a else next(iter(self.iban_locales))
        s = self.faker(self.iban_locales[cc]).iban()              # country -> Faker locale map is data (engine.yaml iban_locales)
        return " ".join(s[i:i + 4] for i in range(0, len(s), 4)) if self.rng.random() < 0.5 else s

    def _imei(self, a: list[str]) -> str:
        s = luhn_complete("".join(self.rng.choice(string.digits) for _ in range(14)))
        return {0: s, 1: f"{s[:2]}-{s[2:8]}-{s[8:14]}-{s[14]}", 2: f"{s[:8]} {s[8:14]} {s[14]}", 3: f"{s[:2]} {s[2:8]} {s[8:14]} {s[14]}"}[self.rng.randrange(4)]

    def _btc(self, a: list[str]) -> str:
        r = self.rng
        if r.random() < 0.3:
            return "bc1" + "".join(r.choice("023456789acdefghjklmnpqrstuvwxyz") for _ in range(r.choice([39, 59])))
        return r.choice("13") + "".join(r.choice(_B58) for _ in range(r.randint(25, 33)))

    def _mac(self, a: list[str]) -> str:
        sep = self.rng.choice([":", "-", ".", ""]) if not a else a[0]
        h = [f"{self.rng.randint(0, 255):02X}" for _ in range(6)]
        return sep.join(h) if sep != "." else ".".join(h[i] + h[i + 1] for i in (0, 2, 4)).lower()

    def _money(self, a: list[str]) -> str:
        r = self.rng
        n = r.choice([r.randint(5, 999), r.randint(1000, 99999), r.randint(100000, 9999999)])
        amount = f"{n:,}" if r.random() < 0.6 else str(n)
        if r.random() < 0.5:
            amount += f".{r.randint(0, 99):02d}"
        roll = r.random()
        if roll < 0.35:      # a real ISO 4217 code before or after the amount (same lists as the currency_amount validator)
            code = r.choice(_PLAIN_CODES)
            return f"{code} {amount}" if r.random() < 0.6 else f"{amount} {code}"
        if roll < 0.40:      # a code that is also a word (ALL, TOP, TRY): only with a money-like amount, as the validator requires
            return f"{r.choice(_WORD_CODES)} {n:,}.{r.randint(0, 99):02d}"
        return self.pool_item("currency_prefix") + amount

    def _latlon(self, a: list[str]) -> str:
        r = self.rng
        la, lo = r.uniform(-60, 70), r.uniform(-170, 175)
        kind = r.randrange(4)
        if kind == 0:
            return f"{la:.{r.randint(4, 6)}f}, {lo:.{r.randint(4, 6)}f}"
        if kind == 1:
            return f"{abs(la):.4f}° {'N' if la >= 0 else 'S'}, {abs(lo):.4f}° {'E' if lo >= 0 else 'W'}"
        if kind == 2:
            return f"({la:.5f}, {lo:.5f})"
        return f"lat {la:.4f} lon {lo:.4f}"
