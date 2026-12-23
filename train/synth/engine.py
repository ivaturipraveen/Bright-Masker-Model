"""Compositional synthetic-data engine (no real data). domain -> style -> frame/cue form -> typed value slots -> text with exact offsets -> packed rows.

Everything that is content lives in yaml under train/synth/data/ (entities/*.yaml, domains, styles, forms, pools, contrast, negatives, noise, names,
engine); this file only holds the algorithm. Output rows use the builder's row format (id, source, group, split, text, spans[[start, end, entity_id]])
plus a `meta` block the gate reads (units: [entity, frame skeleton, cue]). Same seed + same data files -> identical rows.
Complexity: O(rows * row length) generation, O(entities) per companion pick, packing is one linear pass (no pairwise work over rows).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import math
import random
import re
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_MAX_DRAWS = 200
DATA = HERE / "data"
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))                       # masker repo root; every path in engine.yaml is relative to it
SLOT = re.compile(r"\{\{|\}\}|\{([^{}]+)\}")
WORD = re.compile(r"[A-Za-z]{5,}")


def _core():
    """dataset_core (the inference tokenizer + alignment check) lives next to the builder; reuse it, never re-implement it."""
    d = str(ROOT / "train" / "dataset")
    if d not in sys.path:
        sys.path.insert(0, d)
    import dataset_core
    return dataset_core


value_held_out = _core().value_held_out     # one definition, shared with the dataset builder's hold-out guard


def _yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_catalog(data_dir: Path = DATA) -> dict:
    cat = {n: _yaml(data_dir / f"{n}.yaml") for n in ("engine", "domains", "styles", "forms", "pools", "contrast", "negatives", "noise", "names")}
    ents: dict = {}
    for f in sorted((data_dir / "entities").glob("*.yaml")):
        for eid, spec in _yaml(f).items():
            if eid in ents:
                raise ValueError(f"entity {eid} is defined twice (second time in {f.name})")
            ents[eid] = spec
    cat["entities"] = ents
    return cat


def resolve_limits(cat: dict) -> tuple[int, int, str]:
    """max_len / max_width exactly as the dataset builder reads them (its `_model_limits`); never hardcoded here."""
    d = str(ROOT / "train" / "dataset")
    if d not in sys.path:
        sys.path.insert(0, d)
    import build_dataset as bd
    cfg = bd.load_config(ROOT / cat["engine"]["limits_recipe"])
    return bd._model_limits(cfg)


def entity_universe(cat: dict) -> list[str]:
    """Entities the model must learn = ENABLED production yaml + enabled registry entities, minus retired labels.
    Mirrors the dataset builder's label_of (production entities with enabled: false are not labels in this recipe and must never be generated).
    No label is excluded for having a regex rule: the model is trained on every label the recipe lists."""
    e = cat["engine"]
    prod = _yaml(ROOT / e["entities_yaml"])["entities"]
    reg = _yaml(ROOT / e["registry_yaml"])["new_entities"]
    ids = {x["id"] for x in prod if x.get("enabled", True)}
    ids |= {x["id"] for x in reg if x.get("enabled", True)}
    return sorted(ids - set(e["retired_entities"]))


@dataclass
class Passage:
    text: str
    spans: list[tuple[int, int, str]]
    units: list[list[str]]                   # [entity, frame skeleton, cue] for every unit that carries a tagged value
    style: str
    domain: str
    words: int = 0
    group: str = ""
    contrast: str = ""                       # contrast-group id, "" = ordinary
    negative: bool = False
    keys: list[str] = field(default_factory=list)  # template keys; all occurrences of a key must stay in one split
    split: str = "train"


@dataclass
class Unit:
    eid: str
    value: str
    cue: str | None = None                   # keyword phrase (None = use one of the entity's full frames)
    neg: bool = False                        # look-alike: written into the text but NOT tagged
    use_frame: bool | None = None            # True = a full sentence frame, False = cue + shared form, None = random (engine.yaml frame_share)


@dataclass
class Ctx:
    domain: str
    style: str
    srng: random.Random                      # per-passage RNG: layout, lead, form, pool fills, names and noise (a contrast set reuses it so only the cue differs)
    form: str | None = None
    pair: str | None = None
    slots: dict = field(default_factory=dict)
    names: bool = True                       # False: hard-negative passages never write a (tagged) person name
    keys: list[str] = field(default_factory=list)  # template keys used in this passage (for split assignment)


class Doc:
    """Text pieces; offsets are computed once at the end, so spans are exact by construction and noise can only touch untagged pieces."""

    def __init__(self) -> None:
        self.parts: list[list] = []          # [text, entity|None]

    def lit(self, t: str) -> None:
        if t:
            self.parts.append([t, None])

    def val(self, t: str, eid: str) -> None:
        self.parts.append([t, eid])

    def render(self) -> tuple[str, list[tuple[int, int, str]]]:
        pos, spans, out = 0, [], []
        for t, eid in self.parts:
            if eid:
                spans.append((pos, pos + len(t), eid))
            out.append(t)
            pos += len(t)
        return "".join(out), spans


class SynthEngine:
    def __init__(self, seed: int, limits: tuple[int, int] | None = None, data_dir: Path = DATA, entities: list[str] | None = None):
        from values import Values
        self.cat = cat = load_catalog(data_dir)
        self.cfg = cat["engine"]
        self.seed, self.rng = seed, random.Random(seed)
        self.max_len, self.max_width = limits or resolve_limits(cat)[:2]
        self.ents = cat["entities"]
        self.eids = sorted(entities if entities is not None else entity_universe(cat))
        for e in self.eids:
            if e not in self.ents:
                raise KeyError(f"no frames/values written for entity {e}")
        self.core = _core()
        self.ref = self.cfg["reference_date"] if isinstance(self.cfg["reference_date"], dt.date) else dt.date.fromisoformat(self.cfg["reference_date"])
        self.pools = cat["pools"]
        self.dom_pools = {d: {**self.pools, **(s.get("pools") or {})} for d, s in cat["domains"].items()}
        self.vals = Values(self.rng, self.pools, self.cfg["date_ranges"], self.ref, self.cfg["faker_locales"], self.cfg["iban_locales"], self.cfg["faker_deny"])
        self.names = cat["names"]
        self.used: Counter = Counter()
        self.stats: Counter = Counter()
        self._w = {}                                                  # cached cumulative weights
        self.groups = cat["contrast"]["groups"]

    # ---------- weighted picks ----------
    def _pick(self, items: list, rng: random.Random | None = None):
        """items: str | {p|t|id: ..., w: weight}. Returns the item (dict or str)."""
        rng = rng or self.rng
        ws = [1.0 if isinstance(i, str) else float(i.get("w", 1)) for i in items]
        return rng.choices(items, ws)[0]

    @staticmethod
    def _text_of(item):
        return item if isinstance(item, str) else item.get("p") or item["t"]

    # ---------- randomness helper ----------
    @contextmanager
    def _random_of(self, rng: random.Random):
        """Temporarily route Values' pools/Faker through the passage RNG (used for matched contrast contexts)."""
        old_v, old_e = self.vals.rng, self.rng
        self.vals.rng = self.rng = rng
        try:
            yield
        finally:
            self.vals.rng, self.rng = old_v, old_e

    # ---------- values ----------
    def value(self, eid: str, rng: random.Random | None = None) -> str:
        spec = self.ents[eid]
        rng = rng or self.rng
        with self._random_of(rng):
            v = self.vals.expand(self._text_of(self._pick(spec["values"], rng)))
            for case, rate in (spec.get("case_variants") or {}).items():       # value-aware noise: only where the entity yaml allows it
                if rng.random() < rate:
                    v = getattr(v, case)()
                    break
        return v

    def clean_row(self, text: str, spans: list[tuple[int, int, str]]):
        """Train on the text production sends the model (text_cleaning.clean_row); None if a tagged value would change."""
        if not hasattr(self, "_cleaner"):
            d = str(ROOT / "train" / "dataset")
            if d not in sys.path:
                sys.path.insert(0, d)
            from text_cleaning import clean_row
            self._cleaner = clean_row
        return self._cleaner(text, spans)

    def _set_domain(self, domain: str) -> None:
        self.vals.pools = self.dom_pools[domain]

    def _name_parts(self, rng: random.Random | None = None) -> tuple[str, str]:
        n = self.names
        rng = rng or self.rng
        loc = rng.choice(n["locales"])
        f = self.vals.faker(loc)
        frac = self.cfg["name_holdout_fraction"]
        for _ in range(_MAX_DRAWS):          # held-out names are reserved for the unseen-name test
            first = f.first_name()
            if not any(c.isspace() for c in first) and not value_held_out(first, frac):
                break
        else:
            raise ValueError(f"no usable first name for locale {loc} after {_MAX_DRAWS} draws")
        for _ in range(_MAX_DRAWS):
            last = f.last_name()
            if not value_held_out(last, frac):
                break
        else:
            raise ValueError(f"no usable last name for locale {loc} after {_MAX_DRAWS} draws")
        if rng.random() < n["middle_initial_rate"]:
            first += f" {rng.choice('ABCDEFGHJKLMNPRSTW')}."
        return first, last

    def _emit_name(self, doc: Doc, part: str, ctx: Ctx, first: str | None = None, last: str | None = None) -> None:
        n = self.names
        rng = ctx.srng
        first, last = (first, last) if first is not None else self._name_parts(rng)
        if part == "first":
            doc.val(first, n["first_label"])
        elif part == "last":
            doc.val(last, n["last_label"])
        else:
            form = self._text_of(self._pick(n["forms"], rng))
            if rng.random() < n["title_rate"]:
                doc.lit(rng.choice(n["titles"]) + " ")
            for lit, slot in self._split(form):
                if slot is None:
                    doc.lit(lit)
                else:
                    doc.val(first if slot == "F" else last, n["first_label"] if slot == "F" else n["last_label"])

    @staticmethod
    def _split(t: str):
        pos = 0
        for m in SLOT.finditer(t):
            yield t[pos:m.start()].replace("{{", "{").replace("}}", "}"), None
            if m.group(1):
                yield "", m.group(1)
            elif m.group(0) in ("{{", "}}"):
                yield m.group(0)[0], None
            pos = m.end()
        yield t[pos:].replace("{{", "{").replace("}}", "}"), None

    # ---------- slot filling ----------
    def _fill(self, template: str, doc: Doc, ctx: Ctx, unit: Unit | None = None) -> None:
        rng = ctx.srng
        for lit, slot in self._split(template):
            if slot is None:
                doc.lit(lit)
                continue
            if slot == "v":
                self._emit_value(doc, unit, ctx)
            elif slot.startswith("p:"):
                with self._random_of(rng):
                    doc.lit(self.vals.pool_item(slot[2:]))
            elif slot.startswith("~"):                                     # optional person name in a layout: keeps names from dominating the label balance
                part = slot[1:]
                if ctx.names and rng.random() < self.names["optional_prob"]:
                    if part == "last_t":
                        doc.lit(rng.choice(self.names["titles"]) + " ")
                    self._emit_name(doc, "last" if part == "last_t" else part, ctx)
                else:
                    doc.lit(rng.choice(self.names["fallback"][part]))
            elif slot == "@name":
                self._emit_name(doc, "name", ctx)
            elif slot in ("@first", "@last"):
                self._emit_name(doc, slot[1:], ctx)
            elif slot.startswith("@"):
                if not ctx.names:                                 # hard-negative passages carry no tagged PII at all (e.g. no layout timestamps)
                    continue
                doc.val(self.value(slot[1:], rng), slot[1:])      # another entity's value, tagged
                self.stats["inline_entity_slots"] += 1
            elif slot == "lead":
                lead = rng.random() < self.cfg["lead_prob"]
                if lead:
                    with self._random_of(rng):
                        doc.lit(self.vals.expand(rng.choice(self.cat["domains"][ctx.domain]["leads"])) + " ")
            elif slot in ctx.slots:
                ctx.slots[slot](doc)
            else:
                raise KeyError(f"unknown slot {{{slot}}} in {template!r}")

    def _emit_value(self, doc: Doc, u: Unit, ctx: Ctx) -> None:
        if u.neg:
            doc.lit(u.value)
        elif u.eid == self.names["pseudo_member"]:                        # a full person name as first_name + last_name spans (name scheme)
            toks = u.value.split()
            if len(toks) == 1:
                doc.val(toks[0], self.names["first_label"])
            else:
                doc.val(" ".join(toks[:-1]), self.names["first_label"])
                doc.lit(" ")
                doc.val(toks[-1], self.names["last_label"])
        else:
            esc = ctx.slots.get("_escape")
            doc.val(esc(u.value) if esc else u.value, u.eid)

    # ---------- units ----------
    @staticmethod
    def _key(cue: str, how: str) -> str:
        w = re.findall(r"[A-Za-z0-9]+", cue)
        return {"plain": cue, "snake": "_".join(x.lower() for x in w), "upper_snake": "_".join(x.upper() for x in w), "kebab": "-".join(x.lower() for x in w),
                "camel": w[0].lower() + "".join(x.capitalize() for x in w[1:]), "title": " ".join(x.capitalize() for x in w), "upper": cue.upper(),
                "lower": cue.lower()}[how]

    def _prose_template(self, u: Unit, ctx: Ctx) -> tuple[str, str]:
        """-> (template with {v}, cue key). Full frame of the entity or a cue placed into a shared form."""
        spec = self._spec(u.eid)
        frames = spec.get("frames") or []
        rng = ctx.srng
        use_frame = u.use_frame if u.use_frame is not None else (u.cue is None and rng.random() < self.cfg["frame_share"])
        if use_frame and frames:
            if not ctx.names:                                      # a negative passage carries no tagged PII: frames with inline @entity slots are skipped
                safe = [f for f in frames if "{@" not in f]
                if safe:
                    t = rng.choice(safe)
                    ctx.keys.append(t)
                    return t, t
            else:
                t = rng.choice(frames)
                ctx.keys.append(t)
                return t, t
        cue = u.cue or rng.choice(spec["cues"])
        form = ctx.form or self._text_of(self._pick(self.cat["forms"]["prose"], rng))
        t = form.replace("{cue}", cue).replace("{Cue}", cue[:1].upper() + cue[1:])
        ctx.keys.append(t)
        return t, cue

    def _spec(self, eid: str) -> dict:
        return self.ents[eid] if eid in self.ents else self.cat["names"]["pseudo_spec"]

    def _unit_kv(self, doc: Doc, u: Unit, ctx: Ctx, style: dict, rec: list) -> None:
        spec = self._spec(u.eid)
        rng = ctx.srng
        cue = u.cue or rng.choice(spec["cues"])
        key = self._key(cue, rng.choice(style["key_forms"]))
        pair = ctx.pair or self._text_of(self._pick(style["pairs"], rng))
        t = pair.replace("{key}", key)
        ctx.keys.append(t)                                 # split by the visible phrasing (same string as metadata frame / prose template)
        rec.append([u.eid, t, cue])
        self._fill(t, doc, ctx, u)

    # ---------- split assignment (template-level: one phrasing lives in exactly one split) ----------
    def split_of(self, key: str) -> str:
        h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)
        return "dev" if h < self.cfg["dev_fraction"] else "train"

    # ---------- passages ----------
    def _domain_of(self, eid: str | None, rng: random.Random) -> str:
        doms = list(self.cat["domains"])
        if eid is not None and eid in self.ents and self.ents[eid].get("domains") and rng.random() >= self.cfg["domain_off_affinity"]:
            return rng.choice(self.ents[eid]["domains"])
        return rng.choices(doms, [self.cat["domains"][d].get("w", 1) for d in doms])[0]

    def _style_of(self, eid: str | None, rng: random.Random) -> str:
        names = [s for s, sp in self.cat["styles"].items() if eid is None or s not in (self.ents.get(eid, {}).get("styles_exclude") or [])]
        return rng.choices(names, [self.cat["styles"][s].get("w", 1) for s in names])[0]

    def _companions(self, domain: str, target: str | None, k: int) -> list[str]:
        pool = [e for e in self.eids if e != target and (not self.ents[e].get("domains") or domain in self.ents[e]["domains"])
                and not self.ents[e].get("no_companion")]
        out = []
        for _ in range(k):
            if not pool:
                break
            e = self.rng.choices(pool, [1.0 / (1 + self.used[x]) ** 2 for x in pool])[0]
            out.append(e)
            pool.remove(e)
        return out

    def passage(self, target: str, *, units: list[Unit] | None = None, domain: str | None = None, style: str | None = None,
                companions: int | None = None, contrast: str = "", negative: bool = False) -> Passage | None:
        """One document: the target unit plus companion units in a style. None (counted in stats) if no valid render in max_attempts."""
        for _ in range(self.cfg["max_attempts"]):
            domain_ = domain or self._domain_of(target, self.rng)
            style_ = style or self._style_of(target, self.rng)
            self._set_domain(domain_)
            k = companions if companions is not None else self.rng.choices(*zip(*[(int(a), b) for a, b in self.cfg["companions"].items()]))[0]
            us = list(units) if units else [Unit(target, self.value(target))]
            for e in self._companions(domain_, target, k):
                us.append(Unit(e, self.value(e)))
            if len(us) > 1:
                self.rng.shuffle(us)
            ctx = Ctx(domain_, style_, self.rng, names=not negative)
            p = self._compose(us, ctx)
            if p is None:
                continue
            p.contrast, p.negative = contrast, negative
            if self._valid(p):
                for u in us:
                    if not u.neg:
                        self.used[u.eid] += 1
                return p
        self.stats[f"passage_failed:{target}"] += 1
        return None

    def _compose(self, units: list[Unit], ctx: Ctx) -> Passage | None:
        style = self.cat["styles"][ctx.style]
        doc, rec = Doc(), []
        kind = style["kind"]
        layout = ctx.srng.choice(style["layouts"])
        if style.get("escape") == "json":
            ctx.slots["_escape"] = lambda v: v.replace("\\", "\\\\").replace('"', '\\"')
        elif style.get("escape") == "csv":
            ctx.slots["_escape"] = lambda v: v.replace('"', '""')
        if kind == "prose":
            ctx.slots["units"] = lambda d: self._prose_units(d, units, ctx, style, rec)
        elif kind == "kv":
            ctx.slots["pairs"] = lambda d: self._kv_pairs(d, units, ctx, style, rec)
        else:
            ctx.slots["table"] = lambda d: self._record(d, units, ctx, style, rec)
        self._fill(layout, doc, ctx)
        self._noise(doc, style, ctx.srng)
        text, spans = doc.render()
        cleaned = self.clean_row(text, spans)
        if cleaned is None:                                    # production cleaning would alter a tagged value (e.g. __ inside a token read as markdown)
            self.stats["rejected:cleaning_changed_value"] += 1
            return None
        text, spans = cleaned
        keys = sorted(set(ctx.keys)) or [text[:60]]
        splits = {self.split_of(k) for k in keys}
        if len(splits) != 1:                                   # units from different template splits would leak dev phrasings into train
            self.stats["rejected:mixed_split"] += 1
            return None
        words = len(self.core.tokenize(text))
        units_meta = [[e, f, c] for e, f, c in rec if e != self.names["pseudo_member"]] + \
            [[lab, f, c] for e, f, c in rec if e == self.names["pseudo_member"] for lab in (self.names["first_label"], self.names["last_label"])]
        return Passage(text, spans, units_meta, ctx.style, ctx.domain, words, keys=keys, split=splits.pop())

    def _prose_units(self, doc: Doc, units: list[Unit], ctx: Ctx, style: dict, rec: list) -> None:
        for i, u in enumerate(units):
            if i:
                doc.lit(ctx.srng.choice(style["unit_sep"]))
            if style.get("unit_prefix"):
                self._fill(ctx.srng.choice(style["unit_prefix"]), doc, ctx)
            t, cue = self._prose_template(u, ctx)
            if not u.neg:
                rec.append([u.eid, t, cue])
            self._fill(t, doc, ctx, u)

    def _kv_pairs(self, doc: Doc, units: list[Unit], ctx: Ctx, style: dict, rec: list) -> None:
        dom = self.cat["domains"][ctx.domain]
        rng = ctx.srng
        rows = [("u", u) for u in units] + [("f", f) for f in rng.sample(dom["kv_fields"], min(len(dom["kv_fields"]), rng.randint(0, 3)))]
        rng.shuffle(rows)
        for i, (kind, x) in enumerate(rows):
            if i:
                doc.lit(style["pair_sep"])
            if style.get("line_prefix"):
                self._fill(style["line_prefix"], doc, ctx)
            if kind == "u":
                self._unit_kv(doc, x, ctx, style, [] if x.neg else rec)
            else:
                key = self._key(x[0], rng.choice(style["key_forms"]))
                self._fill(self._text_of(self._pick(style["pairs"], rng)).replace("{key}", key).replace("{v}", "{p:%s}" % x[1]), doc, ctx)

    def _record(self, doc: Doc, units: list[Unit], ctx: Ctx, style: dict, rec: list) -> None:
        """CSV / table: a header line of keys and one data line, values in the same column order."""
        dom = self.cat["domains"][ctx.domain]
        rng = ctx.srng
        cols = [("u", u) for u in units] + [("f", f) for f in rng.sample(dom["kv_fields"], min(len(dom["kv_fields"]), rng.randint(1, 3)))]
        rng.shuffle(cols)
        sep, kf = style["cell_sep"], rng.choice(style["key_forms"])
        keys = []
        for kind, x in cols:
            if kind == "u":
                cue = x.cue or rng.choice(self._spec(x.eid)["cues"])
                keys.append(self._key(cue, kf))
                ctx.keys.append("csv:" + cue)
                if not x.neg:
                    rec.append([x.eid, f"{cue} | column", cue])
            else:
                keys.append(self._key(x[0], kf))
        doc.lit(style["head_prefix"] + sep.join(keys) + style["head_suffix"] + "\n")
        if style.get("rule"):
            doc.lit(style["rule"].replace("{cells}", "|".join(["---"] * len(cols))) + "\n")
        doc.lit(style["row_prefix"])
        for i, (kind, x) in enumerate(cols):
            if i:
                doc.lit(sep)
            q = style.get("quote_if_contains")
            if kind == "u":
                v = x.value
                quoted = bool(q) and any(c in v for c in q)
                if quoted:
                    doc.lit('"')
                self._emit_value(doc, x, Ctx(ctx.domain, ctx.style, rng, slots={"_escape": lambda s: s.replace('"', '""')} if quoted else {}))
                if quoted:
                    doc.lit('"')
            else:
                with self._random_of(rng):
                    doc.lit(self.vals.pool_item(x[1]))
        doc.lit(style["row_suffix"])

    # ---------- noise (untagged text only) ----------
    def _noise(self, doc: Doc, style: dict, r: random.Random | None = None) -> None:
        n = self.cat["noise"]
        allowed, r = set(style.get("noise", n["transforms"])), r or self.rng
        lits = [p for p in doc.parts if p[1] is None]
        if not lits:
            return
        if "case" in allowed:
            x = r.random()
            if x < n["upper"]:
                for p in lits:
                    p[0] = p[0].upper()
            elif x < n["upper"] + n["lower"]:
                for p in lits:
                    p[0] = p[0].lower()
        if "typo" in allowed and r.random() < n["typo"]:
            for _ in range(r.randint(1, n["max_typos"])):
                p = r.choice(lits)
                ws = list(WORD.finditer(p[0]))
                if ws:
                    m = r.choice(ws)
                    w, i = m.group(), r.randint(1, len(m.group()) - 2)
                    op = r.choice(n["typo_ops"])
                    w2 = {"swap": w[:i] + w[i + 1] + w[i] + w[i + 2:], "drop": w[:i] + w[i + 1:], "dup": w[:i] + w[i] + w[i:]}[op]
                    p[0] = p[0][:m.start()] + w2 + p[0][m.end():]
        if "double_space" in allowed:
            for p in lits:
                if r.random() < n["double_space"]:
                    p[0] = p[0].replace(" ", "  ", 1)
        if "unicode" in allowed and r.random() < n["unicode"]:
            for p in lits:
                for a, b in n["unicode_map"].items():
                    if a in p[0] and r.random() < 0.5:
                        p[0] = p[0].replace(a, r.choice(b))
        if "linebreak" in allowed and r.random() < n["linebreak"]:
            p = r.choice(lits)
            i = [m.start() for m in re.finditer(r" ", p[0])]
            if i:
                j = r.choice(i)
                p[0] = p[0][:j] + "\n" + p[0][j + 1:]

    # ---------- validation ----------
    def _valid(self, p: Passage) -> bool:
        for s, e, i in p.spans:
            if not p.text[s:e].strip() or p.text[s:e] != p.text[s:e].strip():
                self.stats[f"rejected:blank_or_padded:{i}"] += 1
                return False
        try:
            g = self.core.to_gliner(p.text, p.spans)
        except self.core.SpanAlignmentError:
            self.stats["rejected:misaligned"] += 1
            return False
        if len(g["tokenized_text"]) > self.max_len:
            self.stats["rejected:too_long"] += 1
            return False
        if any(b - a + 1 > self.max_width for a, b, _ in g["ner"]):
            self.stats["rejected:wider_than_max_width"] += 1
            return False
        return True

    # ---------- contrast groups ----------
    def contrast_set(self, group: dict) -> list[Passage]:
        """Matched contexts: one value, one layout/style/domain, only the cue (hence the label) changes between members."""
        gid, members = group["id"], group["members"]
        sseed = self.rng.getrandbits(48)
        shape = self._pick(group["shapes"])
        active = set(self.eids) | {self.names["pseudo_member"]}
        eligible = [m for m in members if m in active and (not shape.get("members") or m in shape["members"])]
        if len(eligible) < 2:
            return []
        domain = self.rng.choice(group.get("domains") or list(self.cat["domains"]))
        style = self.rng.choice(group.get("styles") or [s for s in self.cat["styles"]])
        self._set_domain(domain)
        value = self.vals.expand(shape["p"])
        form = self._text_of(self._pick(self.cat["forms"]["prose"]))
        pair = self._text_of(self._pick(self.cat["styles"][style].get("pairs") or [""]))
        set_split = "dev" if self.rng.random() < self.cfg["dev_fraction"] else "train"
        out = []
        for m in eligible:
            spec = self._spec(m)
            framed = self.rng.random() < self.cfg["contrast_frame_share"] and bool(spec.get("frames"))
            cue = None if framed else self.rng.choice(spec["cues"])
            p = self._contrast_passage(m, Unit(m, value, cue, use_frame=framed), domain, style, sseed, form, pair, gid)
            if p and p.split == set_split:                     # keep the whole matched set in one split; never leak its phrasings
                out.append(p)
        return out if len(out) >= 2 else []

    def _contrast_passage(self, target, unit, domain, style, sseed, form, pair, gid) -> Passage | None:
        for attempt in range(self.cfg["max_attempts"]):
            self._set_domain(domain)
            ctx = Ctx(domain, style, random.Random(f"{sseed}:{attempt}"), form=form, pair=pair)   # same seed for every member: same layout, lead, pools, names, noise
            p = self._compose([unit], ctx)
            if p and self._valid(p):
                p.contrast = gid
                self.used[target] += 1
                return p
        self.stats[f"passage_failed:{target}"] += 1
        return None

    def contrast_negative(self, group: dict) -> Passage | None:
        """The same value shape under a cue that is NOT PII (order number, checksum, ...): no tag, so precision improves."""
        if not group.get("neg_cues"):
            return None
        shape = self._pick(group["shapes"])
        domain = self.rng.choice(group.get("domains") or list(self.cat["domains"]))
        self._set_domain(domain)
        value = self.vals.expand(shape["p"])
        cue = self.rng.choice(group["neg_cues"])
        eid = group["members"][0]
        return self.passage(eid, units=[Unit(eid, value, cue, neg=True)], domain=domain, companions=self.cfg["neg_companions"],
                            negative=True, contrast=group["id"])

    def global_negative(self) -> Passage | None:
        spec = self._pick(self.cat["negatives"]["items"])
        domain = self._domain_of(None, self.rng)
        self._set_domain(domain)
        value = self.vals.expand(spec["n"] if isinstance(spec["n"], str) else self.rng.choice(spec["n"]))
        t = self.rng.choice(spec["frames"])
        u = Unit("__neg__", value, neg=True)
        for _ in range(self.cfg["max_attempts"]):
            style = self.rng.choices(list(self.cat["styles"]), [self.cat["styles"][s].get("w", 1) for s in self.cat["styles"]])[0]
            if self.cat["styles"][style]["kind"] != "prose":
                continue
            ctx = Ctx(domain, style, self.rng, names=False)
            doc = Doc()
            style_ = self.cat["styles"][style]
            ctx.slots["units"] = lambda d: self._fill(t, d, ctx, u)
            ctx.keys.append(t)
            self._fill(self.rng.choice(style_["layouts"]), doc, ctx)
            self._noise(doc, style_, ctx.srng)
            text, spans = doc.render()
            cleaned = self.clean_row(text, spans)
            if cleaned is None:
                self.stats["rejected:cleaning_changed_value"] += 1
                continue
            text, spans = cleaned
            p = Passage(text, spans, [], style, domain, len(self.core.tokenize(text)), negative=True,
                        keys=sorted(set(ctx.keys)), split=self.split_of(t))
            if self._valid(p):
                return p
        return None

    # ---------- generation + packing ----------
    def generate(self, rows_per_entity: int) -> tuple[list[dict], dict]:
        c, passages = self.cfg, []
        for e in self.eids:
            for _ in range(rows_per_entity):
                p = self.passage(e)
                if p:
                    passages.append(p)
        n_c = math.ceil(rows_per_entity * c["contrast_share"])
        active = set(self.eids) | {self.names["pseudo_member"]}
        for g in self.groups:
            live = [m for m in g["members"] if m in active]      # a disabled production label cannot be a contrast member; keep the rest
            if len(live) < 2:
                continue
            g = {**g, "members": live}
            for _ in range(n_c):
                passages.extend(self.contrast_set(g))
            if g.get("neg_cues"):
                for _ in range(math.ceil(rows_per_entity * c["group_negative_share"])):
                    p = self.contrast_negative(g)
                    if p:
                        passages.append(p)
        for _ in range(math.ceil(len(self.eids) * rows_per_entity * c["global_negative_share"])):
            p = self.global_negative()
            if p:
                passages.append(p)
        self.rng.shuffle(passages)
        passages.sort(key=lambda p: p.split)                 # keep each split contiguous so packing never mixes them (stable: random within split)
        rows = self.pack(passages)
        return rows, {"passages": len(passages), "rows": len(rows), **{k: v for k, v in sorted(self.stats.items())}}

    def pack(self, passages: list[Passage]) -> list[dict]:
        """Pack short passages into one row up to the model's max_len (in inference tokens). One linear pass; a span is never cut (passages are whole)."""
        pc, rng, rows, i = self.cfg["pack"], self.rng, [], 0
        join_words = {j: len(self.core.tokenize(j)) for j in pc["joiners"]}
        while i < len(passages):
            first = passages[i]
            i += 1
            members, total = [first], first.words
            if rng.random() >= pc["single_share"]:
                target = int(self.max_len * rng.uniform(pc["fill_lo"], pc["fill_hi"]))
                joiner = rng.choice(pc["joiners"])
                while i < len(passages) and passages[i].split == first.split and total + join_words[joiner] + passages[i].words <= target:
                    total += join_words[joiner] + passages[i].words
                    members.append(passages[i])
                    i += 1
            else:
                joiner = pc["joiners"][0]
            rows.append(self._row(members, joiner, len(rows)))
        out = []
        for r in rows:
            try:
                g = self.core.to_gliner(r["text"], [tuple(s) for s in r["spans"]])
            except self.core.SpanAlignmentError:
                self.stats["dropped_row:misaligned"] += 1
                continue
            if len(g["tokenized_text"]) > self.max_len or any(b - a + 1 > self.max_width for a, b, _ in g["ner"]):
                self.stats["dropped_row:over_limit"] += 1
                continue
            out.append(r)
        return out

    def _row(self, ps: list[Passage], joiner: str, n: int) -> dict:
        text, spans, units, off = [], [], [], 0
        keys = sorted({k for p in ps for k in p.keys})
        for k, p in enumerate(ps):
            if k:
                text.append(joiner)
                off += len(joiner)
            text.append(p.text)
            spans += [[s + off, e + off, i] for s, e, i in p.spans]
            units += p.units
            off += len(p.text)
        text_ = "".join(text)
        group = "synth:" + hashlib.sha1("\n".join(keys).encode()).hexdigest()[:10]
        split = ps[0].split
        return {"id": f"synth-{n:07d}", "source": "synth", "group": group, "split": split, "text": text_, "spans": spans,
                "meta": {"span_text": [text_[s:e_] for s, e_, _ in spans], "styles": [p.style for p in ps], "domains": [p.domain for p in ps], "units": units,
                         "contrast": sorted({p.contrast for p in ps if p.contrast}), "negative_passages": sum(p.negative for p in ps)}}


def git_head(repo: Path = ROOT) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
