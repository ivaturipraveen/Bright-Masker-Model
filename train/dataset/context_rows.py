"""Row sources of the training. Code only: every pattern, word list, format and frame is in a yaml file next to this one
(duration_patterns.yaml, date_label_patterns.yaml, date_time_frames.yaml, weak_entity_contexts.yaml, name_contexts.yaml).
Randomness comes from the random.Random / Faker passed in, so a build is deterministic. Every file is validated on load and
fails loudly (FramesError): nothing falls back silently."""
from __future__ import annotations

import calendar
import random
import re
import string
from pathlib import Path

import yaml


class FramesError(ValueError):
    """A recipe data file is missing or malformed; the build must stop rather than guess."""


def _yaml(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FramesError(f"data file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise FramesError(f"{path}: expected a mapping at the top level")
    return data


# ---- span filters: remove tagged spans that are not PII under the product policy (durations, form labels, bare years) ----
class SpanFilters:
    """For each entry {labels, file}: a span of one of `labels` is dropped when its text matches a `drop_if` regex and no `keep_if` regex.
    Patterns are searched (not anchored) so "Within 24 hours of request" matches; keep_if protects clock times / digits."""

    def __init__(self, entries: list[tuple[frozenset, list, list]]):
        self.entries = entries

    @classmethod
    def load(cls, items: list[dict], root: Path | None = None) -> "SpanFilters":
        out = []
        for it in items:
            p = Path(it["file"])
            data = _yaml(p if p.is_absolute() or root is None else root / p)
            try:
                drop = [re.compile(x) for x in data["drop_if"]]
                keep = [re.compile(x) for x in data.get("keep_if", [])]
            except (KeyError, re.error, TypeError) as exc:
                raise FramesError(f"{it['file']}: bad drop_if/keep_if ({exc})") from exc
            out.append((frozenset(it["labels"]), drop, keep))
        return cls(out)

    def drops(self, label: str, text: str) -> bool:
        return any(label in labels and any(r.search(text) for r in drop) and not any(r.search(text) for r in keep)
                   for labels, drop, keep in self.entries)


# ---- token expansion ----
_TOKEN = re.compile(r"\{(\w+)(?::([^{}]*))?\}")


def _dt_tokens(dt, lang: dict, suffixes: dict) -> dict[str, str]:
    h12 = dt.hour % 12 or 12
    day = dt.day
    suffix = suffixes["teen"] if 11 <= day % 100 <= 13 else suffixes.get(day % 10, suffixes["default"])
    ap = "PM" if dt.hour >= 12 else "AM"
    return {"Y": str(dt.year), "YY": f"{dt.year % 100:02d}", "m": str(dt.month), "mm": f"{dt.month:02d}", "d": str(day), "dd": f"{day:02d}",
            "Month": lang["months"][dt.month - 1], "Mon": lang["months_abbr"][dt.month - 1],
            "Wd": lang["weekdays"][dt.weekday()], "Wdabbr": lang["weekdays_abbr"][dt.weekday()], "ord": f"{day}{suffix}",
            "H": str(dt.hour), "HH": f"{dt.hour:02d}", "h12": str(h12), "hh12": f"{h12:02d}", "MM": f"{dt.minute:02d}", "SS": f"{dt.second:02d}",
            "AP": ap, "ap": ap.lower(), "dotap": ".".join(ap.lower()) + "."}


def expand(template: str, rng: random.Random, lists: dict, dt_tokens: dict | None = None) -> str:
    """Replace {i:lo-hi[:width]}, {pick:list}, {L} (random capital letter), {r:n} (n random letters/digits) and, when given, the date/time tokens. Unknown token -> FramesError."""
    def sub(m: re.Match) -> str:
        name, arg = m.group(1), m.group(2)
        if name == "i":
            rng_s, _, width = (arg or "").partition(":")
            lo, _, hi = rng_s.partition("-")
            try:
                return str(rng.randint(int(lo), int(hi))).zfill(int(width or 0))
            except ValueError as exc:
                raise FramesError(f"bad integer token {m.group(0)!r}") from exc
        if name == "pick":
            if arg not in lists or not lists[arg]:
                raise FramesError(f"unknown list {arg!r} in {template!r}")
            return rng.choice(lists[arg])
        if name == "L":
            return rng.choice(string.ascii_uppercase)
        if name == "r":          # {r:n} n random lower-case letters and digits (passwords, tokens)
            return "".join(rng.choices(string.ascii_lowercase + string.digits, k=int(arg or 8)))
        if dt_tokens and name in dt_tokens:
            return dt_tokens[name]
        raise FramesError(f"unknown token {m.group(0)!r} in {template!r}")
    return _TOKEN.sub(sub, template)


# ---- date / time rows ----
DT_LABELS = ("date_general", "time_of_day", "date_time_stamp")


def load_date_time(path: Path) -> dict:
    spec = _yaml(path)
    for k in ("years", "lang", "ordinal_suffixes", "lists", "formats", "frames", "negative_frames"):
        if k not in spec:
            raise FramesError(f"{path}: missing key {k!r}")
    for label in DT_LABELS:
        if not spec["formats"].get(label) or not spec["frames"].get(label):
            raise FramesError(f"{path}: {label} needs formats and frames")
        bad = [f for f in spec["frames"][label] if f.count("{value}") != 1]
        if bad:
            raise FramesError(f"{path}: frames of {label} need exactly one {{value}}: {bad[:2]}")
        for f in spec["formats"][label]:
            if not isinstance(f, dict) or "fmt" not in f or not all(l in spec["lang"] for l in f.get("langs", ["en"])):
                raise FramesError(f"{path}: bad format entry {f!r}")
    return spec


def _random_dt(spec: dict, rng: random.Random):
    from datetime import datetime
    y = rng.randint(spec["years"]["min"], spec["years"]["max"])
    m = rng.randint(1, 12)
    return datetime(y, m, rng.randint(1, calendar.monthrange(y, m)[1]), rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59))


def dt_value(spec: dict, label: str, rng: random.Random) -> str:
    """A random date / clock time / timestamp in one of the formats of `label`."""
    f = rng.choice(spec["formats"][label])
    lang = spec["lang"][rng.choice(f.get("langs", ["en"]))]
    return expand(f["fmt"], rng, spec["lists"], _dt_tokens(_random_dt(spec, rng), lang, spec["ordinal_suffixes"]))


def dt_positive(spec: dict, label: str, frame: str, rng: random.Random) -> tuple[str, list[tuple[int, int, str]]]:
    """One row: the frame with a formatted date / clock time / timestamp at {value}; only the value is tagged."""
    value = dt_value(spec, label, rng)
    head, tail = frame.split("{value}")
    head, tail = expand(head, rng, spec["lists"]), expand(tail, rng, spec["lists"])
    return head + value + tail, [(len(head), len(head) + len(value), label)]


def dt_negative(spec: dict, frame: str, rng: random.Random) -> str:
    """A hard negative: years as titles, versions, page ranges, part numbers, durations, ratios. Nothing is tagged."""
    return expand(frame, rng, spec["lists"], _dt_tokens(_random_dt(spec, rng), spec["lang"]["en"], spec["ordinal_suffixes"]))


# ---- weak entities (occupation_title, employment_status, unique_id negatives; database_connection_string contexts) ----
def load_weak(path: Path) -> dict:
    spec = _yaml(path)
    for k in ("lists", "negatives", "positive_frames"):
        if k not in spec:
            raise FramesError(f"{path}: missing key {k!r}")
    for eid in spec.get("positive_values", {}):
        if eid not in spec["positive_frames"]:
            raise FramesError(f"{path}: positive_values for {eid} without positive_frames")
    for eid, frames in spec["positive_frames"].items():
        bad = [f for f in frames if f.count("{value}") != 1]
        if bad:
            raise FramesError(f"{path}: frames of {eid} need exactly one {{value}}: {bad[:2]}")
    return spec


# ---- name contexts (court style, legal prose, forms, tables) ----
NAME_FIELDS = {"first": "first_name", "last": "last_name", "first2": "first_name", "last2": "last_name", "initial": "first_name"}


def load_names(path: Path) -> dict:
    spec = _yaml(path)
    for k in ("titles", "frames"):
        if not spec.get(k):
            raise FramesError(f"{path}: missing key {k!r}")
    allowed = set(NAME_FIELDS) | {"title", "title2"}
    for f in spec["frames"]:
        fields = {x[1] for x in string.Formatter().parse(f) if x[1]}
        if not fields & set(NAME_FIELDS) or not fields <= allowed:
            raise FramesError(f"{path}: frame {f!r} must use name fields {sorted(allowed)} and at least one tagged one")
    return spec


def name_context_row(spec: dict, frame: str, rng: random.Random, fake) -> tuple[str, list[tuple[int, int, str]]]:
    """Titles are untagged text; first / last / initial values are tagged (an initial is a first_name span, as in name_rows.py)."""
    from dataset_core import render
    vals = {"title": (rng.choice(spec["titles"]), None), "title2": (rng.choice(spec["titles"]), None),
            "first": (fake.first_name(), "first_name"), "last": (fake.last_name(), "last_name"),
            "first2": (fake.first_name(), "first_name"), "last2": (fake.last_name(), "last_name"),
            "initial": (rng.choice(string.ascii_uppercase) + ".", "first_name")}
    return render(frame, **vals)


# ---- tagged context groups (product-name negatives, coordinated names, directories, hard name formats) ----
_ROW_MARK = re.compile(r"\[\[(\w+)\]\]")
_TRANSFORMS = {"upper": str.upper, "lower": str.lower, "title": str.title}
_FROM_KINDS = ("fake", "entity", "list", "listn", "combo")


def _field_name(name: str) -> str:
    return name.rstrip(string.digits)           # first2 / first3: the same field, an independent draw


def load_tagged(path: Path) -> dict:
    spec = _yaml(path)
    for k in ("fields", "lists", "rows", "groups", "joiners"):
        if not isinstance(spec.get(k), dict) or not spec[k]:
            raise FramesError(f"{path}: missing key {k!r}")
    for name, f in spec["fields"].items():
        kind, _, arg = str(f.get("from", "")).partition(":")
        if kind not in _FROM_KINDS or not arg:
            raise FramesError(f"{path}: field {name!r} has a bad 'from' {f.get('from')!r}")
        if kind in ("list", "listn") and not spec["lists"].get(arg):
            raise FramesError(f"{path}: field {name!r} uses unknown list {arg!r}")
        if kind == "combo" and not all(spec["lists"].get(a) for a in arg.split(",")):
            raise FramesError(f"{path}: field {name!r} uses unknown lists in {arg!r}")
    if not isinstance(spec.get("max_redraws"), int) or spec["max_redraws"] < 0:
        raise FramesError(f"{path}: max_redraws must be a non-negative integer")
    for key in ("two", "last_join"):
        if not spec["joiners"].get(key):
            raise FramesError(f"{path}: joiners.{key} is missing")
    texts = {f"row:{k}": v for k, v in spec["rows"].items()}
    for g, body in spec["groups"].items():
        if not body.get("frames"):
            raise FramesError(f"{path}: group {g!r} has no frames")
        texts.update({f"{g}:{i}": f for i, f in enumerate(body["frames"])})
    for where, t in texts.items():
        for m in _ROW_MARK.finditer(t):
            if m.group(1) not in spec["rows"]:
                raise FramesError(f"{path}: {where}: unknown row template {m.group(1)!r}")
        for _, field, fmt, _ in string.Formatter().parse(_ROW_MARK.sub("", t)):
            if field is None:
                continue
            if _field_name(field) not in spec["fields"] or (fmt and fmt not in _TRANSFORMS):
                raise FramesError(f"{path}: {where}: unknown field or transform in {{{field}:{fmt}}}")
    return spec


def _draw(spec: dict, name: str, rng: random.Random, fake, entity_value) -> str | None:
    kind, _, arg = spec["fields"][name]["from"].partition(":")
    if kind == "fake":
        return getattr(fake, arg)()
    if kind == "entity":
        return entity_value(arg)
    if kind == "list":
        return rng.choice(spec["lists"][arg])
    if kind == "combo":
        return " ".join(rng.choice(spec["lists"][a]) for a in arg.split(","))
    items = rng.sample(spec["lists"][arg], rng.choice((2, 3)))          # listn
    j = spec["joiners"]
    return rng.choice(j["two"]).join(items) if len(items) == 2 else ", ".join(items[:-1]) + rng.choice(j["last_join"]) + items[-1]


def tagged_row(spec: dict, frame: str, rng: random.Random, fake, entity_value, rejects=None) -> tuple[str, list[tuple[int, int, str]]] | None:
    """One row of a tagged group. entity_value(entity_id) -> a generated value or None (then the row is skipped, the caller counts it).
    rejects(value) -> True when the value must not be used (it equals a test-set identifier): a tagged value is drawn again, up to spec max_redraws times,
    so a chance collision of a common pool value never costs a whole multi-value row."""
    frame = _ROW_MARK.sub(lambda m: "\n".join([spec["rows"][m.group(1)]] * rng.randint(2, 4)), frame)
    out, spans, pos = [], [], 0
    for literal, field, fmt, _ in string.Formatter().parse(frame):
        out.append(literal)
        pos += len(literal)
        if field is None:
            continue
        name = _field_name(field)
        for _ in range(1 + (spec["max_redraws"] if rejects and spec["fields"][name]["label"] else 0)):
            v = _draw(spec, name, rng, fake, entity_value)
            if not v or not (rejects and spec["fields"][name]["label"] and rejects(v)):
                break
        if not v:
            return None
        v = _TRANSFORMS[fmt](v) if fmt else v
        label = spec["fields"][name]["label"]
        if label:
            spans.append((pos, pos + len(v), label))
        out.append(v)
        pos += len(v)
    return "".join(out), spans
