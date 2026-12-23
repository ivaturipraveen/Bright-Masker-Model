"""Build the GLiNER fine-tuning dataset (recipe: train/configs/dataset.yaml, negatives: train/dataset/data/negatives.yaml).
    python train/dataset/fetch_nemotron.py                                # once: Nemotron-PII train split (public, CC BY 4.0)
    python train/dataset/build_dataset.py [--config PATH] [--out DIR] [--set a.b=value ...]
    python train/dataset/build_dataset.py --verify train/data/builds/<version>    # check files against manifest.json
Output (immutable per version; a new recipe is a new version dir; train/data/ is git-ignored): train.jsonl / dev.jsonl (character offsets, entity ids),
train_gliner.json / dev_gliner.json (token format the trainer reads), manifest.json (hashes, counts, failures, repo state).
Writes only under paths.out_dir; reads the masker repo, never changes it."""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import re
import importlib.util
import json
import os
import random
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_core import Guard, SpanAlignmentError, value_held_out, conflict_groups, pick_negatives, render, strip_keyword_prefix, to_gliner  # noqa: E402
from name_rows import MODES, context_pools, name_row_ctx  # noqa: E402
from name_scheme import apply_name_scheme  # noqa: E402
from external_sources import load_privy  # noqa: E402
from text_cleaning import clean_row  # noqa: E402
from new_entities import load_registry  # noqa: E402
from overlap_rows import load_overlap, named_generators  # noqa: E402
from new_generators import build_defs  # noqa: E402
import context_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # repo root; every path in the config is relative to it


class BuildError(RuntimeError):
    """A quality gate of the recipe failed; no dataset is published."""


def _deep_update(base: dict, over: dict) -> dict:
    """Overlay `over` on `base`, mapping by mapping. A mapping that holds `_replace: true` replaces the inherited one instead of merging
    (a recipe can drop an inherited key, e.g. a test set whose file no longer exists)."""
    for k, v in over.items():
        if isinstance(v, dict) and v.get("_replace"):
            base[k] = {a: b for a, b in v.items() if a != "_replace"}
        else:
            base[k] = _deep_update(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def load_config(path: Path, overrides: dict | None = None) -> dict:
    """Read a recipe. `extends: other.yaml` (relative to this file) loads that recipe first and overlays this one on it."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _deep_update(load_config(path.parent / parent), cfg)
    return _deep_update(cfg, copy.deepcopy(overrides or {}))


def _p(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def _root_path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else ROOT / p


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_limits(cfg: dict) -> tuple[int, int, str]:
    """max_len / max_width of the model being trained. The fine-tuned weights are git-ignored, so on a fresh pod the
    local gliner_config.json does not exist: fall back to the base model's config (the same limits, they come from its architecture)."""
    local = _p(cfg, "model_config")
    if local.exists():
        c, src = json.loads(local.read_text(encoding="utf-8")), str(local.relative_to(ROOT) if local.is_relative_to(ROOT) else local)
    else:
        from huggingface_hub import hf_hub_download
        c, src = json.loads(Path(hf_hub_download(cfg["base_model"], "gliner_config.json")).read_text(encoding="utf-8")), f"hf:{cfg['base_model']}"
    return c["max_len"], c["max_width"], src


def _label_sampling_max_types(cfg: dict) -> int | None:
    """Maximum label types per example of the fine-tuning recipe named by `finetune_recipe`; None when the recipe names none.
    Read from the training recipe itself so the dataset cap cannot drift from the trainer's label_sampling.max_types."""
    path = cfg.get("finetune_recipe")
    if not path:
        return None
    p = _root_path(path)
    if not p.is_file():
        raise BuildError(f"finetune_recipe not found: {path}")
    ls = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("label_sampling") or {}
    mt = ls.get("max_types")
    if not isinstance(mt, int) or isinstance(mt, bool) or mt < 1:
        raise BuildError(f"{path}: label_sampling.max_types must be a positive integer, got {mt!r}")
    return mt


def _short(display: str) -> str:
    for sep in ("/", "("):
        display = display.split(sep)[0]
    return display.strip().lower()


class Recorder:
    """Collects rows, counts every failure by source (nothing is skipped silently)."""

    def __init__(self, guard: Guard, label_of: dict[str, str], max_len: int, max_width: int, max_types: int | None = None):
        self.rows: list[dict] = []
        self.guard, self.label_of = guard, label_of
        self.max_len, self.max_width = max_len, max_width       # limits of the model being trained (its gliner_config.json)
        self.max_types = max_types                                # training recipe label_sampling.max_types: max distinct positive types per row
        self.limits_source = ""
        self.fail: Counter = Counter()
        self.guard_drops: Counter = Counter()
        self.seen: set[str] = set()
        self.strip_prefix: dict | None = None          # {pattern, keep_if, external}: set by the builder from the config
        self.prefix_stripped: Counter = Counter()
        self.span_filters: context_rows.SpanFilters | None = None     # spans that are not PII under the product policy (durations, form labels, bare years)
        self.span_dropped: Counter = Counter()
        self.clean_text = False                                   # set from the config (`text_cleaning`)
        self.skeleton_cap = 0                                     # 0 = off; max rows sharing one template skeleton (`near_duplicate_cap`)
        self.skeletons: Counter = Counter()
        self.value_rule_exempt: set[str] = set()                  # sources whose rows skip the exact-value rule (Nemotron: vocabulary values such as "high school")
        self.holdout_drops: Counter = Counter()
        self.name_holdout: tuple[float, frozenset[str]] | None = None   # (fraction, name entity ids): rows naming a held-out name are dropped (unseen-name test)

    def add(self, source: str, group: str, split: str, text: str, spans: list[tuple[int, int, str]], key: str = "") -> bool:
        """spans carry entity ids; converted to gliner labels when the gliner record is written."""
        if self.clean_text:                                  # the model must train on the text production sends it
            cleaned = clean_row(text, spans)
            if cleaned is None:
                self.fail[f"{source}:cleaning_changed_a_value"] += 1
                return False
            text, spans = cleaned
        sp = self.strip_prefix
        if sp and source not in sp["external"]:             # tag the value, not its keyword (own generators only; Nemotron is not ours to edit)
            narrowed = [(*strip_keyword_prefix(text, s, e, sp["pattern"], sp["keep_if"]), i) for s, e, i in spans]
            self.prefix_stripped[source] += sum(1 for a, b in zip(spans, narrowed) if a[:2] != b[:2])
            spans = narrowed
        if self.span_filters and spans:
            kept = [t for t in spans if not self.span_filters.drops(t[2], text[t[0]:t[1]])]
            self.span_dropped[source] += len(spans) - len(kept)
            if not kept:                                             # nothing left to learn from this row: reject it, never keep it as an untagged "negative" by accident
                self.fail[f"{source}:all_spans_filtered"] += 1
                return False
            spans = kept
        if self.max_types is not None and len({i for *_, i in spans}) > self.max_types:
            self.fail[f"{source}:too_many_positive_types"] += 1          # the collator would drop labels; reject the row instead of training on a cut list
            return False
        try:
            g = to_gliner(text, [(s, e, i) for s, e, i in spans])       # alignment gate (ids as stand-in labels)
        except SpanAlignmentError:
            self.fail[f"{source}:misaligned:{key}"] += 1
            return False
        if len(g["tokenized_text"]) > self.max_len:                     # GLiNER would truncate and could cut a tagged span
            self.fail[f"{source}:too_long"] += 1
            return False
        wide = [i for a, b, i in g["ner"] if b - a + 1 > self.max_width]   # a span wider than max_width cannot be predicted
        if wide:
            self.fail[f"{source}:wider_than_max_width:{wide[0]}"] += 1
            return False
        skel = _skeleton(text, spans) if self.skeleton_cap else ""
        if self.skeleton_cap and self.skeletons[skel] >= self.skeleton_cap:   # same template, only the PII values differ: cap it so one template cannot dominate.
            self.fail[f"{source}:near_duplicate"] += 1                         # Checked BEFORE the guard: a capped row makes the generator retry, and those retries must not
            return False                                                       # inflate the guard's drop share (that share is what detects a generator copying test data)
        why = self.guard.reason(text, [text[s:e] for s, e, _ in spans], source not in self.value_rule_exempt)
        if why:
            self.guard_drops[f"{source}:{why.split(' ')[0]}"] += 1
            return False
        if self.name_holdout and any(i in self.name_holdout[1] and any(value_held_out(w, self.name_holdout[0]) for w in text[s:e].split())
                                     for s, e, i in spans):
            self.holdout_drops[source] += 1                   # by design, not contamination: kept out of the guard's drop share
            return False
        if text in self.seen:
            self.fail[f"{source}:duplicate"] += 1
            return False
        if self.skeleton_cap:
            self.skeletons[skel] += 1
        self.seen.add(text)
        self.rows.append({"id": f"{source}-{len(self.rows):07d}", "source": source, "group": group, "split": split,
                          "text": text, "spans": [[s, e, i] for s, e, i in sorted(spans)]})
        return True


_DIGIT, _LETTERS = re.compile(r"\d"), re.compile(r"[^\W\d_]+")


def _shape(value: str) -> str:
    return _LETTERS.sub("A", _DIGIT.sub("0", value))


def _skeleton(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Template key: each tagged value becomes its label plus its SHAPE (digits -> 0, letter runs -> A), so rows that differ only in a name share a key
    but different date or id formats do not (the format is what the model must learn for those labels)."""
    out, pos = [], 0
    for st, en, i in sorted(spans):
        out.append(text[pos:st] + f"<{i}:{_shape(text[st:en])}>")
        pos = en
    return _DIGIT.sub("0", "".join(out) + text[pos:])


def _split_items(items: list, frac: float, rng: random.Random) -> tuple[list, list]:
    """Hold out whole items (templates, frames) for dev: at least one, never all."""
    order = items[:]
    rng.shuffle(order)
    n_dev = min(len(order) - 1, max(1, round(len(order) * frac))) if len(order) > 1 else 0
    return order[n_dev:], order[:n_dev]


def _gen_shape(kind: str, rng: random.Random, n: int = 0) -> str:
    if kind == "digits":
        return str(rng.randint(10 ** (n - 1), 10 ** n - 1))
    if kind == "semver":
        return f"{rng.randint(0, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 40)}"
    if kind == "percent":
        return f"{rng.randint(1, 99)}%"
    if kind == "year":
        return str(rng.randint(1950, 2030))
    if kind == "http_status":
        return str(rng.choice([200, 301, 400, 401, 403, 404, 429, 500, 502, 503]))
    if kind == "hex_color":
        return "#" + "".join(rng.choices("0123456789abcdef", k=6))
    if kind == "sku":
        return "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2)) + f"-{rng.randint(1000, 99999)}"
    if kind == "measurement":
        return f"{rng.randint(2, 900)} {rng.choice(['cm', 'mm', 'kg', 'lb', 'ft', 'm'])}"
    raise BuildError(f"unknown shape kind {kind!r} in negatives.yaml")


def _fill(n: int, factor: int, attempt) -> int:
    """Call attempt() until it succeeded n times or n * factor tries were used (a generator may fail on rare draws)."""
    done = tries = 0
    while done < n and tries < n * factor:
        tries += 1
        if attempt():
            done += 1
    return done


def _dev_n(n: int, floor: int = 20) -> int:
    return max(floor, n // 20)               # dev gets about 5% of a train quota, at least `floor`


class _Build:
    """One dataset build. Each method adds the rows of one source; the call order in run() fixes the order in which the
    random generator is consumed, so the output is deterministic (tested by byte-identical rebuilds)."""

    def __init__(self, cfg: dict):
        self.cfg, self.q, self.nq = cfg, cfg["quotas"], cfg["negatives"]
        self.rng = random.Random(cfg["seed"])
        random.seed(cfg["seed"])             # the existing value generators draw from the global `random` and Faker
        ents = yaml.safe_load(_p(cfg, "entities_yaml").read_text(encoding="utf-8"))["entities"]
        ents = [e for e in ents if not e.get("models")]       # the base entities; those with `models` are built via new_entities.yaml
        self.label_of = {e["id"]: e["gliner_label"] for e in ents if e.get("enabled", True)}
        self.display = {e["id"]: _short(e.get("display_name") or e["id"]) for e in ents}
        self.neg_cfg = yaml.safe_load(_p(cfg, "negatives_yaml").read_text(encoding="utf-8"))
        spec = importlib.util.spec_from_file_location("entity_templates", _p(cfg, "generator_module"))
        self.gd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.gd)
        self.gd.fake.seed_instance(cfg["seed"])
        self.gd.REFERENCE_DATE = cfg["reference_date"]        # generated dates are relative to this, never to the build day
        self.registry = self._load_registry(cfg)
        for e in self.registry:                                     # their training sources (public data or a generator) live in new_entities.yaml
            self.label_of[e["id"]] = e["gliner_label"]
            self.display[e["id"]] = _short(e["display_name"])
        self.defs = {k: v for k, v in self.gd.ENTITY_DEFS.items() if k in self.label_of}
        self.defs.update(build_defs(self.gd.fake, self.rng, {e["id"] for e in self.registry if e.get("generator")}))
        missing = sorted(set(self.label_of) - set(self.defs) - {e["id"] for e in self.registry if e["source"] == "nemotron"})
        if missing:
            raise BuildError(f"entities without a generator: {missing}")
        guard = Guard(_load_tests(cfg), cfg["guard"]["ngram"], cfg["guard"]["max_shared_ngrams"], cfg["guard"]["min_value_chars"], cfg["guard"].get("value_max_test_rows"),
                      ngram_tests=_load_tests(cfg, set(cfg["guard"].get("ngram_exempt_sources", []))) if cfg["guard"].get("ngram_exempt_sources") else None)
        max_len, max_width, limits_source = _model_limits(cfg)
        self.rec = Recorder(guard, self.label_of, max_len, max_width, max_types=_label_sampling_max_types(cfg))
        self.rec.clean_text = bool(cfg.get("text_cleaning", False))
        self.rec.skeleton_cap = int(cfg.get("near_duplicate_cap", 0))
        self.rec.limits_source = limits_source
        self.rec.value_rule_exempt = set(cfg["guard"].get("value_rule_exempt_sources", []))
        if cfg["guard"].get("holdout_name_entities"):                   # off when a recipe does not list them (the production recipe does: test_dataset_recipe)
            sys.path.insert(0, str(ROOT / "train" / "synth"))
            import engine as synth_engine                               # the hold-out fraction has one home: train/synth/data/engine.yaml
            self.rec.name_holdout = (synth_engine.load_catalog()["engine"]["name_holdout_fraction"], frozenset(cfg["guard"]["holdout_name_entities"]))
        if cfg.get("context_rows", {}).get("span_filters"):
            self.rec.span_filters = context_rows.SpanFilters.load(cfg["context_rows"]["span_filters"], ROOT)
        vp = cfg.get("value_prefix_strip")
        if vp:
            self.rec.strip_prefix = {"pattern": vp["pattern"], "keep_if": vp.get("keep_if", ""), "external": set(cfg["guard"].get("external_sources", []))}
        self.gen_fail: Counter = Counter()
        self.dev_frac = cfg["dev"]["template_holdout_fraction"]
        self.exempt = set(cfg["width_limited_entities"])
        self.tmpl_split: dict[str, tuple[list, list]] = {}
        self.eids = sorted(self.defs)
        self.extra_gens: dict = {}                       # value generators for entities that have none in ENTITY_DEFS (only used by overlap rows)
        if cfg.get("context_rows", {}).get("date_time"):
            dts = context_rows.load_date_time(_root_path(cfg["context_rows"]["date_time"]["file"]))
            self.extra_gens = {label: (lambda label=label: context_rows.dt_value(dts, label, self.rng)) for label in context_rows.DT_LABELS if label in self.label_of}

    @staticmethod
    def _load_registry(cfg: dict) -> list[dict]:
        ne = cfg.get("new_entities")
        if not ne:
            return []
        tiers = set(ne["include_tiers"])
        if not tiers <= {"A", "B", "N"}:
            raise BuildError(f"new_entities.include_tiers has unknown tiers: {sorted(tiers - {'A', 'B', 'N'})}")
        return [e for e in load_registry(_p(cfg, "new_entities")) if e["tier"] in tiers]

    def names(self) -> None:
        """First/last/full name rows in the shapes the old data lacked (lists, "Last, First", initials, suffixes, titles)."""
        nr = self.cfg.get("new_entities", {}).get("name_rows")
        if not nr or "first_name" not in self.label_of:
            return
        pools = dict(zip(("train", "dev"), context_pools(self.cfg["new_entities"]["dev_context_holdout_fraction"], self.rng)))
        for split in ("train", "dev"):
            def attempt() -> bool:
                mode = MODES[1] if self.rng.random() < nr["parts_share"] else MODES[0]
                text, spans, shape, ctx = name_row_ctx(self.rng, self.gd.fake, mode, pools[split])
                return self.rec.add("names", f"names:{shape}:{ctx}", split, text, spans, shape)
            _fill(nr[split], 4, attempt)

    def _frames_split(self, frames: list) -> tuple[list, list]:
        return _split_items(list(range(len(frames))), self.dev_frac, self.rng)

    def _add_each(self, source: str, n_train: int, ids: tuple[list, list], make) -> None:
        """Rows of one context source: train from the train frames, dev (n/20, at least 20) from the held-out frames. make(frame) -> (text, spans)."""
        for split, frames, n in (("train", ids[0], n_train), ("dev", ids[1], _dev_n(n_train))):
            if not frames or not n:
                continue

            def attempt() -> bool:
                f = self.rng.choice(frames)
                try:
                    row = make(f)
                except context_rows.FramesError:
                    raise
                except Exception as exc:
                    self.gen_fail[f"{source}:{type(exc).__name__}"] += 1
                    return False
                return bool(row) and self.rec.add(source, f"{source}:{f}", split, row[0], row[1], source)
            _fill(n, 4, attempt)

    def context_sources(self) -> None:
        """Context sources: date / time rows and their hard negatives, weak-entity negatives and contexts, name contexts.
        Frames, formats and word lists are in the yaml files named by the config; this method only schedules them."""
        c, rng = self.cfg.get("context_rows"), self.rng
        if not c:
            return
        dtc = c.get("date_time")
        if dtc:
            spec = context_rows.load_date_time(_root_path(dtc["file"]))
            for label, n in dtc["positives"].items():
                tr, dev = self._frames_split(list(range(len(spec["frames"][label]))))
                keys = lambda ids, label=label: [f"{label}:{i}" for i in ids]          # the group names the label too: two labels never share a group
                self._add_each("dt_pos", n, (keys(tr), keys(dev)),
                               lambda k, label=label: context_rows.dt_positive(spec, label, spec["frames"][label][int(k.rsplit(":", 1)[1])], rng))
            neg = spec["negative_frames"]
            self._add_each("dt_neg", dtc["negatives"], self._frames_split(list(range(len(neg)))), lambda i: (context_rows.dt_negative(spec, neg[i], rng), []))
        wc = c.get("weak_entities")
        if wc:
            spec = context_rows.load_weak(_root_path(wc["file"]))
            neg = spec["negatives"]
            self._add_each("weak_neg", wc["negatives"], self._frames_split(list(range(len(neg)))), lambda i: (context_rows.expand(neg[i], rng, spec["lists"]), []))
            for eid, n in wc.get("positives", {}).items():
                if eid not in self.defs:
                    raise BuildError(f"context_rows.weak_entities.positives: unknown entity {eid}")
                frames, values = spec["positive_frames"][eid], spec.get("positive_values", {}).get(eid)

                def make(i, eid=eid, frames=frames, values=values):
                    v = context_rows.expand(rng.choice(values), rng, spec["lists"]) if values else self.value_of(eid)
                    return render(frames[i], value=(v, eid)) if v else None
                self._add_each("weak_pos", n, self._frames_split(list(range(len(frames)))), make)
        tc = c.get("tagged_contexts")
        if tc:
            spec = context_rows.load_tagged(_root_path(tc["file"]))
            used = {f["label"] for f in spec["fields"].values() if f["label"]}
            if not used <= set(self.label_of):
                raise BuildError(f"context_rows.tagged_contexts: labels not in this profile: {sorted(used - set(self.label_of))}")
            for g, n in tc["groups"].items():
                fr = spec["groups"][g]["frames"]
                self._add_each(f"ctx_{g}", n, self._frames_split(list(range(len(fr)))),
                               lambda i, fr=fr: context_rows.tagged_row(spec, fr[i], rng, self.gd.fake, self.value_of, self._leaks_test_value))
        nc = c.get("name_contexts")
        if nc and {"first_name", "last_name"} <= set(self.label_of):
            spec = context_rows.load_names(_root_path(nc["file"]))
            fr = spec["frames"]
            self._add_each("ctx_names", nc["train"], self._frames_split(list(range(len(fr)))), lambda i: context_rows.name_context_row(spec, fr[i], rng, self.gd.fake))

    def _leaks_test_value(self, v: str) -> bool:
        return self.rec.guard.reason("", [v]) is not None          # the guard's own value rule, applied while drawing

    def value_of(self, eid: str) -> str | None:
        try:
            v = self.defs[eid]["generator"]()
        except Exception as exc:             # a generator may legitimately raise on rare draws; it is counted and quota-checked
            self.gen_fail[f"{eid}:{type(exc).__name__}"] += 1
            return None
        if not isinstance(v, str) or not v or v != v.strip():
            self.gen_fail[f"{eid}:bad_value"] += 1
            return None
        return v

    def _templates(self, eid: str, split: str) -> list:
        return self.tmpl_split[eid][0 if split == "train" else 1]

    # 1. single-entity template rows (existing generators and templates)
    def single(self) -> None:
        q, dev_n = self.q, self.cfg["dev"]["single_per_entity_dev"]
        for eid, d in self.defs.items():
            self.tmpl_split[eid] = _split_items(list(range(len(d["templates"]))), self.dev_frac, self.rng)
            for split, quota in (("train", q.get("single_per_entity_overrides", {}).get(eid, q["single_per_entity"])), ("dev", dev_n)):
                ids = self._templates(eid, split)

                def attempt() -> bool:
                    v = self.value_of(eid)
                    if v is None:
                        return False
                    t = self.rng.choice(ids)
                    try:
                        text, spans = render(d["templates"][t], value=(v, eid))
                    except (KeyError, IndexError, ValueError):
                        self.gen_fail[f"{eid}:template_{t}"] += 1
                        return False
                    return bool(spans) and self.rec.add("single", f"{eid}:t{t}", split, text, spans, eid)

                done = _fill(quota, 4, attempt)
                if split == "train" and eid not in self.exempt and done < quota * q["min_single_fraction"]:
                    raise BuildError(f"entity {eid} reached only {done}/{quota} single rows; fix its generator or templates")

    # 2. value-before-label / embedded frames (config, not copied from any test set)
    def frames(self) -> None:
        frames = self.cfg["value_frames"]
        tr, dev = _split_items(list(range(len(frames))), self.dev_frac, self.rng)
        for eid in self.defs:
            for split, ids, n in (("train", tr, self.q["value_frame_per_entity"]), ("dev", dev, 3)):
                def attempt() -> bool:
                    v = self.value_of(eid)
                    if v is None:
                        return False
                    f = self.rng.choice(ids)
                    text, spans = render(frames[f], value=(v, eid), name=(self.display[eid], None))
                    return self.rec.add("frame", f"frame:{f}", split, text, spans, eid)
                _fill(n, 4, attempt)

    # negative fragments: sentences about PII vocabulary with no value (pure negatives and the negative half of mixed rows)
    def negative_vocabulary(self) -> None:
        n = self.neg_cfg
        self.terms = sorted(set(n["terms"]) | {self.display[e] for e in self.defs})
        self.nouns = [x for g in n["common_nouns"].values() for x in g]
        self.frame_sets = {"term": n["term_frames"], "noun": n["common_noun_frames"],
                           "shape": [(sh, f) for sh in n["shapes"] for f in sh["frames"]]}
        self.frame_split = {k: _split_items(list(range(len(v))), self.dev_frac, self.rng) for k, v in self.frame_sets.items()}
        rng = self.rng
        self.makers = {"term": lambda f: f.format(term=rng.choice(self.terms)),
                       "noun": lambda f: f.format(noun=rng.choice(self.nouns)),
                       "shape": lambda sf: sf[1].format(shape=_gen_shape(sf[0]["kind"], rng, sf[0].get("n", 0)))}

    def neg_fragment(self, split: str) -> tuple[str, str]:
        kind = self.rng.choice(sorted(self.makers))
        i = self.rng.choice(self.frame_split[kind][0 if split == "train" else 1])
        return self.makers[kind](self.frame_sets[kind][i]), f"neg_{kind}:{i}"

    def make_multi(self, split: str, k_lo: int, k_hi: int):
        """k tagged template renderings joined into one text; every value in it is tagged. None if a generator failed."""
        parts = []
        for eid in self.rng.sample(self.eids, self.rng.randint(k_lo, k_hi)):
            v, ids = self.value_of(eid), self._templates(eid, split)
            if v is None or not ids:
                return None
            parts.append((eid, v, self.rng.choice(ids)))
        sep, pre = self.rng.choice(self.cfg["doc_joiners"]), self.rng.choice(self.cfg["doc_prefixes"])
        text, off, spans = pre, len(pre), []
        for n_part, (eid, v, t) in enumerate(parts):
            frag, sp = render(self.defs[eid]["templates"][t], value=(v, eid))
            if n_part:
                text, off = text + sep, off + len(sep)
            spans += [(s + off, e + off, i) for s, e, i in sp]
            text, off = text + frag, off + len(frag)
        return (text, spans) if spans else None

    # 3. multi-entity rows
    def multi(self) -> None:
        q = self.q
        for split, n in (("train", q["multi_entity_docs"]), ("dev", max(1, q["multi_entity_docs"] // 20))):
            def attempt() -> bool:
                row = self.make_multi(split, q["multi_entity_min"], q["multi_entity_max"])
                return bool(row) and self.rec.add("multi", "multi:" + split, split, row[0], row[1], "multi")
            _fill(n, 4, attempt)

    # mixed rows: real values AND a keyword-only mention in one text (the contrast the model gets wrong)
    def mixed(self) -> None:
        n_train = self.nq["mixed_pii_with_keyword"]
        for split, n in (("train", n_train), ("dev", _dev_n(n_train))):
            def attempt() -> bool:
                row = self.make_multi(split, 1, 3)
                if not row:
                    return False
                frag, _ = self.neg_fragment(split)
                text, spans = row
                if self.rng.random() < 0.5:
                    shift = len(frag) + 1
                    text, spans = frag + " " + text, [(s + shift, e + shift, i) for s, e, i in spans]
                else:
                    text = text + " " + frag
                return self.rec.add("mixed", "mixed:" + split, split, text, spans, "mixed")
            _fill(n, 4, attempt)

    # long documents: tagged pieces and keyword-only sentences in one paragraph-sized text
    def long_documents(self) -> None:
        n_train = self.q["long_documents"]
        for split, n in (("train", n_train), ("dev", _dev_n(n_train))):
            def attempt() -> bool:
                text, spans = "", []
                for _ in range(self.rng.randint(*self.q["long_doc_parts"])):
                    sep = self.rng.choice(self.cfg["neg_joiners"]) if text else ""
                    if self.rng.random() < 0.3:
                        text += sep + self.neg_fragment(split)[0]
                        continue
                    row = self.make_multi(split, 1, 3)
                    if row:
                        off = len(text) + len(sep)
                        text += sep + row[0]
                        spans += [(a + off, b + off, i) for a, b, i in row[1]]
                return bool(spans) and self.rec.add("longdoc", "longdoc:" + split, split, text, spans, "longdoc")
            _fill(n, 4, attempt)

    # 4. confusable pairs (existing DISAMBIGUATION_TEMPLATES, rendered with exact offsets)
    def disambiguation(self) -> None:
        templates = self.gd.DISAMBIGUATION_TEMPLATES
        tr, dev = _split_items(list(range(len(templates))), self.dev_frac, self.rng)
        for split, ids, n in (("train", tr, self.q["disambiguation_per_template"]), ("dev", dev, 10)):
            for t in ids:
                item = templates[t]
                if any(eid not in self.label_of for _, eid, _ in item["entities"]):
                    self.gen_fail[f"disamb_{t}:unknown_entity"] += 1
                    continue

                def attempt() -> bool:
                    try:
                        vals = {key: (gen(), eid) for key, eid, gen in item["entities"]}
                        text, spans = render(item["text_template"], **vals)
                    except Exception as exc:
                        self.gen_fail[f"disamb_{t}:{type(exc).__name__}"] += 1
                        return False
                    return self.rec.add("disamb", f"disamb:{t}", split, text, spans, str(t))
                _fill(n, 4, attempt)

    # 4b. overlap rows: confusable neighbours and names inside identifiers; spec is new_overlap.yaml (data)
    def overlap(self) -> None:
        ov = self.cfg.get("new_entities", {}).get("overlap")
        if not ov or not (ov["per_template_train"] or ov["per_template_dev"]):
            return
        items = load_overlap(self.cfg["paths"]["overlap_spec"], set(self.label_of))
        named = named_generators(self.gd.fake, self.rng)
        tr, dev = _split_items(list(range(len(items))), self.dev_frac, self.rng)
        for split, ids, n in (("train", tr, ov["per_template_train"]), ("dev", dev, ov["per_template_dev"])):
            for t in ids:
                item = items[t]

                def attempt() -> bool:
                    try:
                        vals = {k: ((named[e["gen"]] if e["gen"] else self.extra_gens.get(e["id"]) or self.defs[e["id"]]["generator"])(), e["id"]) for k, e in item["entities"].items()}
                        text, spans = render(item["template"], **vals)
                    except Exception as exc:
                        self.gen_fail[f"overlap_{t}:{type(exc).__name__}"] += 1
                        return False
                    return self.rec.add("overlap", f"overlap:{t}", split, text, spans, str(t))
                _fill(n, 4, attempt)

    # 5. hard negatives: no PII value, nothing tagged
    def negatives(self) -> None:
        nq, rec = self.nq, self.rec
        if nq["include_fixed_hard_negatives"]:
            for i, sent in enumerate(self.gd.HARD_NEGATIVES):
                rec.add("neg_fixed", f"neg_fixed:{i % 20}", "dev" if i % 10 == 0 else "train", sent, [], "fixed")
        for eid, d in self.defs.items():                         # keyword present, value absent
            for split, n in (("train", nq.get("keyword_without_value_overrides", {}).get(eid, nq["keyword_without_value_per_entity"])), ("dev", 3)):
                ids = self._templates(eid, split)

                def attempt() -> bool:
                    t = self.rng.choice(ids)
                    try:
                        text, _ = render(d["templates"][t], value=(self.rng.choice(self.cfg["absent_values"]), None))
                    except (KeyError, IndexError, ValueError):
                        return False
                    return rec.add("neg_keyword", f"{eid}:t{t}", split, text, [], eid)
                _fill(n, 4, attempt)
        for split, n in (("train", nq["composed_sentences"]), ("dev", _dev_n(nq["composed_sentences"]))):
            def attempt() -> bool:
                frs = [self.neg_fragment(split) for _ in range(self.rng.randint(1, nq["compose_max"]))]
                text = self.rng.choice(self.cfg["neg_joiners"]).join(t for t, _ in frs)
                return rec.add("neg_composed", frs[0][1], split, text, [], "composed")
            _fill(n, 6, attempt)

    # 5b. synthetic engine (train/synth): human-like rows from domains x styles x frames, with contrast groups; same gates as every other source
    def synth(self) -> None:
        sy = self.cfg.get("synth")
        if not sy:
            return
        sys.path.insert(0, str(ROOT / "train" / "synth"))
        import engine as synth_engine
        eng = synth_engine.SynthEngine(sy["seed"], (self.rec.max_len, self.rec.max_width), entities=sy.get("entities"))
        rows, _ = eng.generate(sy["rows_per_entity"])
        for r in rows:
            unknown = {i for _, _, i in r["spans"]} - set(self.label_of)
            if unknown:                                                      # a label this recipe does not train (smaller profile): counted, never silent
                self.gen_fail[f"synth:label_not_in_recipe:{sorted(unknown)[0]}"] += 1
                continue
            self.rec.add("synth", r["group"], r["split"], r["text"], [tuple(x) for x in r["spans"]], "synth")

    def run(self) -> tuple[Recorder, Counter, dict]:
        self.single()
        self.frames()
        self.negative_vocabulary()
        self.multi()
        self.mixed()
        self.long_documents()
        self.disambiguation()
        self.overlap()
        self.synth()
        self.negatives()
        self.names()
        self.context_sources()
        nem_stats = _nemotron(self.cfg, self.rec, self.rng, self.registry)       # 6. Nemotron-PII train split, mapped labels only
        nem_stats["privy"] = _privy(self.cfg, self.rec, self.rng)                # 6b. privy (MIT): weak kinds in structured text
        nem_stats["rehearsal"] = _rehearsal(self.cfg, self.rec, self.rng, self.label_of)   # 6c. the starting checkpoint's own data (continual fine-tuning)
        return self.rec, self.gen_fail, nem_stats


def floors_from_previous(prev_train: Path, fraction: float, entity_ids, base: dict | None = None) -> dict:
    """Per-label floor = `fraction` of that label's tagged train rows in the previous dataset version, so a new recipe
    can never quietly cut the examples of a label it does not target (an earlier recipe did). Never lowers a floor in `base`."""
    if not 0 < fraction <= 1:
        raise BuildError(f"label_floor_fraction must be in (0, 1], got {fraction}")
    if not Path(prev_train).is_file():
        raise BuildError(f"label_floor_from: previous dataset not found: {prev_train}")
    ids, counts = set(entity_ids), Counter()
    with open(prev_train, encoding="utf-8") as f:
        for line in f:
            counts.update(i for _, _, i in json.loads(line)["spans"] if i in ids)         # replay ids (nv:) are not entities
    floors = dict(base or {})
    for e, n in counts.items():
        floors[e] = max(floors.get(e, 0), int(n * fraction))
    return floors


def build(cfg: dict, out_dir: Path | None = None) -> dict:
    b = _Build(cfg)
    rec, gen_fail, nem_stats = b.run()
    floors = {e["id"]: cfg["new_entities"]["min_train_rows"] for e in b.registry}
    lf = cfg["guard"].get("label_floor_from")                 # {train: <train.jsonl of the last build>, fraction: 0.9}
    if lf:
        floors = floors_from_previous(_p({"paths": {"x": lf["train"]}}, "x"), lf["fraction"], b.label_of, base=floors)
        floors.update({e: cfg["new_entities"]["min_train_rows"] for e in lf.get("exempt", [])})
    return _publish(cfg, rec, gen_fail, nem_stats, b.label_of, out_dir, floors)


def _load_tests(cfg: dict, skip_sources: set | frozenset = frozenset()):
    """Every file in paths.test_sets feeds the contamination guard: .jsonl (id, text, spans[].text), .csv (Example ID, Original Query),
    .json exam sample ({rows: [{uid, text, spans[start,end]}]}). The type is read from the file extension."""
    tests = []
    for name in cfg["paths"]["test_sets"]:
        path = _p_abs(cfg, name)
        if not path.is_file():                                # a listed test set that is gone must stop the build, never be skipped (the guard would silently weaken)
            raise BuildError(f"leak-guard test set {name!r} not found: {path}")
        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r.get("source") not in skip_sources:
                    tests.append((r["id"], r["text"], [s["text"] for s in r["spans"]]))
        elif path.suffix == ".csv":
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    tests.append((r["Example ID"], r["Original Query"], []))
        elif path.suffix == ".json":
            for r in json.loads(path.read_text(encoding="utf-8"))["rows"]:
                tests.append((r["uid"], r["text"], [r["text"][s["start"]:s["end"]] for s in r["spans"]]))
        else:
            raise BuildError(f"unsupported test set type {path.suffix!r}: {path}")
    return tests


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def check_no_exact_matches(rows: list[dict], tests: list) -> int:
    """Raise BuildError when a training text equals a test text (case and whitespace ignored). Returns the number of test rows checked. O(rows + tests)."""
    by_text = {_norm(t): tid for tid, t, _ in tests}
    hit = [(r["id"], by_text[_norm(r["text"])]) for r in rows if _norm(r["text"]) in by_text]
    if hit:
        raise BuildError(f"{len(hit)} training texts equal a test text, e.g. {hit[:3]}")
    return len(tests)


def _p_abs(cfg: dict, name: str) -> Path:
    """A test-set path; ${VAR} and ~ are expanded (sets kept outside the repo, e.g. the sealed set). An unset variable stops the build."""
    raw = os.path.expanduser(os.path.expandvars(cfg["paths"]["test_sets"][name]))
    if "$" in raw:
        raise BuildError(f"leak-guard test set {name!r}: environment variable not set in {cfg['paths']['test_sets'][name]!r}")
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def _privy(cfg: dict, rec: Recorder, rng: random.Random) -> dict:
    pc = cfg.get("privy")
    if not pc:
        return {}
    kept: Counter = Counter()
    hold = cfg["dev"]["nemotron_holdout_fraction"]
    for f in pc["files"]:
        for uid, text, spans, tid in load_privy(_p(cfg, "privy_dir") / f, pc["label_map"], pc["untagged_ok"], pc["min_chars"], pc["max_chars"],
                                                  pc["per_label_cap"], rng):
            dev = int(hashlib.sha256(("privy" + tid).encode()).hexdigest(), 16) % 1000 < hold * 1000     # whole templates go to dev
            if rec.add("privy", "privy:" + tid, "dev" if dev else "train", text, spans, "privy"):
                kept.update({i for _, _, i in spans})
    return {"rows_by_label": dict(kept.most_common())}


def _rehearsal(cfg: dict, rec: Recorder, rng: random.Random, label_of: dict[str, str]) -> dict:
    """Experience replay for continual fine-tuning: a random sample of the data the starting checkpoint was trained on (GLiNER json:
    tokenized_text + ner [start_tok, end_tok, label]) is mixed back in, so the new run does not erase what that checkpoint learned.
    Text is the tokens joined by single spaces (offsets exact by construction); labels map back to entity ids by their GLiNER wording."""
    rc = cfg.get("rehearsal")
    if not rc:
        return {}
    to_id = {lab: eid for eid, lab in label_of.items()} | dict(rc.get("label_map_extra", {}))
    stats: Counter = Counter()
    for split, key, n in (("train", "train_file", rc["train_rows"]), ("dev", "dev_file", rc["dev_rows"])):
        path = Path(os.path.expanduser(os.path.expandvars(rc[key])))
        if not path.is_file():
            raise BuildError(f"rehearsal {key} not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        for k in rng.sample(range(len(data)), min(n, len(data))):
            toks, ner = data[k]["tokenized_text"], data[k]["ner"]
            if any(l not in to_id for *_, l in ner):
                stats["unknown_label_rows"] += 1
                continue
            starts, pos = [], 0
            for t in toks:
                starts.append(pos)
                pos += len(t) + 1
            spans = [(starts[a], starts[b] + len(toks[b]), to_id[l]) for a, b, l in ner]
            stats[split] += rec.add("rehearsal", f"rehearsal:{split}:{k}", split, " ".join(toks), spans, "rehearsal")
    return dict(stats)


def _nemotron(cfg: dict, rec: Recorder, rng: random.Random, registry: list[dict] | None = None) -> dict:
    q, mp = cfg["quotas"], dict(cfg["nemotron_label_map"])
    ne = cfg.get("new_entities", {})
    new_ids = {e["id"] for e in registry or []}
    mp.update({e["nemotron_label"]: e["id"] for e in registry or [] if e["tier"] == "A"})      # Tier A rows are kept, not dropped as "ambiguous"
    parts_share = ne.get("nemotron_name_parts_share", 0) if {"first_name", "last_name"} <= new_ids else 0
    intl = set(ne.get("nemotron_intl_labels", []))
    ok_untagged = set(cfg["nemotron_untagged_ok"]) - set(mp)
    merge = cfg["nemotron_merge_adjacent_names"]
    path = _p(cfg, "nemotron_train")
    blockers: Counter = Counter()
    cands, pool = [], []
    for r in _read_nemotron(path):
        if not q["nemotron_min_chars"] <= len(r["text"]) <= q["nemotron_max_chars"]:
            continue
        sp = ast.literal_eval(r["spans"]) if isinstance(r["spans"], str) else r["spans"]
        if r["locale"] != q["nemotron_locale"] and not (intl and {d["label"] for d in sp} & intl):
            continue
        pool.append((r["uid"], r["text"], sp))                          # replay pool: every eligible row, whatever its labels
        bad = {d["label"] for d in sp if d["label"] not in mp and d["label"] not in ok_untagged}
        if bad:
            blockers.update(bad)
            continue
        cands.append((r["uid"], r["text"], sp))
    eligible = len(cands)
    cands.sort(key=lambda c: c[0])
    rng.shuffle(cands)
    kept, kept_uids = 0, set()
    hold = cfg["dev"]["nemotron_holdout_fraction"]
    per_label: Counter = Counter()

    def take(uid: str, text: str, sp: list[dict]) -> bool:
        parts = int(hashlib.sha256(("names" + uid).encode()).hexdigest(), 16) % 1000 < parts_share * 1000
        rmp = {**mp, "first_name": "first_name", "last_name": "last_name"} if parts else mp
        spans = _nemotron_spans(text, sp, rmp, merge and not parts)
        dev = int(hashlib.sha256(uid.encode()).hexdigest(), 16) % 1000 < hold * 1000
        if spans and rec.add("nemotron", "nemotron:" + uid, "dev" if dev else "train", text, spans, "nemotron"):
            if not dev:
                per_label.update({i for _, _, i in spans})
            return True
        return False

    quota = ne.get("nemotron_per_label_quota", 0)
    if quota:                                                # stratified pass: rare new labels first, so each reaches its quota
        for label in sorted({m for m in new_ids}):
            for uid, text, sp in cands:
                if per_label[label] >= quota:
                    break
                if uid not in kept_uids and any(mp.get(d["label"]) == label or (label in ("first_name", "last_name") and d["label"] == label) for d in sp):
                    if take(uid, text, sp):
                        kept_uids.add(uid)
                        kept += 1
    for uid, text, sp in cands:
        if kept >= q["nemotron_rows"]:
            break
        if uid not in kept_uids and take(uid, text, sp):
            kept_uids.add(uid)
            kept += 1
    stats = {"eligible_rows": eligible, "kept_rows": kept, "dropped_for_unmapped_label": dict(blockers.most_common(15))}
    rp = ne.get("replay")
    if rp and rp.get("rows"):
        stats["replay"] = _replay(cfg, rp, pool, kept_uids, rec, hold)
    return stats


REPLAY_PREFIX = "nv:"


def replay_labels(cfg: dict) -> list[str]:
    """NVIDIA's own label names; [] when the recipe has no replay file (v2)."""
    if "replay_labels" not in cfg["paths"]:
        return []
    return yaml.safe_load(_p(cfg, "replay_labels").read_text(encoding="utf-8"))["labels"]


def _replay(cfg: dict, rp: dict, pool: list, used_uids: set, rec: Recorder, hold: float) -> dict:
    """Rows not already used, tagged with NVIDIA's own label names (ids `nv:<label>`), so the 55 original labels keep being trained.
    A stratified pass first gives every label its quota of train rows, then the rest is filled up to rp["rows"]."""
    native = set(replay_labels(cfg))
    rows = {"train": 0, "dev": 0}
    per_label: Counter = Counter()
    unknown: Counter = Counter()

    def take(uid: str, text: str, sp: list[dict]) -> bool:
        if any(d["label"] not in native for d in sp):
            unknown.update(d["label"] for d in sp if d["label"] not in native)
            return False
        spans = [(d["start"], d["end"], REPLAY_PREFIX + d["label"]) for d in sorted(sp, key=lambda d: d["start"])
                 if d["end"] > d["start"] and text[d["start"]:d["end"]] == text[d["start"]:d["end"]].strip()]
        dev = int(hashlib.sha256(uid.encode()).hexdigest(), 16) % 1000 < hold * 1000
        if spans and rec.add("replay", "replay:" + uid, "dev" if dev else "train", text, spans, "replay"):
            rows["dev" if dev else "train"] += 1
            if not dev:
                per_label.update({i[len(REPLAY_PREFIX):] for _, _, i in spans})
            return True
        return False

    taken = set(used_uids)
    quota = rp.get("per_label_quota", 0)
    for label in sorted(native):
        for uid, text, sp in pool:
            if per_label[label] >= quota:
                break
            if uid not in taken and any(d["label"] == label for d in sp) and take(uid, text, sp):
                taken.add(uid)
    for uid, text, sp in pool:
        if rows["train"] + rows["dev"] >= rp["rows"]:
            break
        if uid not in taken and take(uid, text, sp):
            taken.add(uid)
    exempt = set(rp.get("width_limited_labels", []))                     # most spans of these exceed max_width tokens: cannot be trained whole
    low = sorted(l for l in native if per_label[l] < rp.get("min_rows_per_label", 0) and l not in exempt)
    if low:
        raise BuildError(f"replay: labels below {rp['min_rows_per_label']} train rows: {low}")
    return {"rows": rows, "labels_expected": len(native), "labels_covered": sum(1 for l in native if per_label[l]),
            "width_limited_labels": sorted(exempt), "train_rows_width_limited": {l: per_label[l] for l in sorted(exempt)},
            "train_rows_per_label_min_max": [min(per_label[l] for l in native), max(per_label[l] for l in native)],
            "skipped_unknown_label": dict(unknown.most_common(5))}


def _read_nemotron(path: Path):
    """Yield dict rows with uid, locale, text, spans from the Nemotron-PII parquet (needs pyarrow) or a jsonl copy of it."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2000, columns=["uid", "locale", "text", "spans"]):
            yield from batch.to_pylist()
    else:
        for line in path.open(encoding="utf-8"):
            yield json.loads(line)


def _nemotron_spans(text: str, sp: list[dict], mp: dict, merge: bool) -> list[tuple[int, int, str]]:
    out: list[list] = []
    for d in sorted(sp, key=lambda d: d["start"]):
        if d["label"] not in mp:
            continue                                   # allowed-untagged label
        s, e, eid = d["start"], d["end"], mp[d["label"]]
        if merge and out and eid == "person_name" and out[-1][2] == "person_name" and text[out[-1][1]:s] == " ":
            out[-1][1] = e
        else:
            out.append([s, e, eid])
    return [(s, e, i) for s, e, i in out if text[s:e] == text[s:e].strip() and e > s]


def _git(repo: Path, *a: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), *a], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def generated_drop_fraction(rows: list[dict], drops, external: list[str]) -> float:
    """Share of attempted rows the contamination guard dropped, over self-generated sources only. External sources (Nemotron, replay)
    are filtered by the same guard, and that is reported, but it is not a sign that a generator copies test data."""
    ext = set(external)
    gen_rows = sum(1 for r in rows if r["source"] not in ext)
    gen_drops = sum(v for k, v in drops.items() if k.split(":")[0] not in ext)
    attempted = gen_rows + gen_drops
    return gen_drops / attempted if attempted else 0.0


def _publish(cfg, rec: Recorder, gen_fail: Counter, nem_stats: dict, label_of: dict, out_dir: Path | None, floors: dict | None = None) -> dict:
    rows = rec.rows
    ns = cfg.get("name_scheme")                              # names as first_name + last_name, and a share kept whole as person_name
    if ns:
        rows = rec.rows = apply_name_scheme(rows, ns)
        retired = set(ns.get("retire", [])) if not ns.get("keep_whole_fraction") else set()
        label_of = {k: v for k, v in label_of.items() if k not in retired}
        left = sorted({i for r in rows for _, _, i in r["spans"] if i in retired})
        if left:
            raise BuildError(f"retired labels still present after the name scheme step: {left}")
    frac = generated_drop_fraction(rows, rec.guard_drops, cfg["guard"].get("external_sources", []))
    if frac > cfg["guard"]["max_dropped_fraction"]:
        raise BuildError(f"contamination guard dropped {frac:.1%} of generated rows ({dict(rec.guard_drops)}): a generator copies test data")
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    if len(dev) < cfg["dev"]["min_dev_rows"]:
        raise BuildError(f"dev set too small: {len(dev)} < {cfg['dev']['min_dev_rows']}")
    neg = sum(1 for r in train if not r["spans"]) / len(train)
    nq = cfg["negatives"]
    if not nq["min_fraction"] <= neg <= nq["max_fraction"]:
        raise BuildError(f"negative share {neg:.3f} outside [{nq['min_fraction']}, {nq['max_fraction']}]")
    per_label = Counter(i for r in train for _, _, i in r["spans"] if i in label_of)          # replay ids (nv:) are not entities
    distinct: dict[str, set] = {}
    for r in train:
        for s, e, i in r["spans"]:
            if i in label_of:
                distinct.setdefault(i, set()).add(r["text"][s:e].lower())
    n_distinct = {i: len(v) for i, v in sorted(distinct.items())}
    floor = cfg["quotas"]["single_per_entity"] * cfg["quotas"]["min_single_fraction"]
    floors = floors or {}
    short = sorted(e for e in label_of if per_label[e] < floors.get(e, floor) and e not in set(cfg["width_limited_entities"]))
    if short:
        raise BuildError(f"entities below their floor of tagged train rows ({floor:.0f}; new entities: {sorted(set(floors.values()))}): {short}")
    # group leakage between train and dev would make dev a memory test
    leak = {r["group"] for r in train} & {r["group"] for r in dev}
    leak = {g for g in leak if not g.startswith(("multi:", "mixed:", "longdoc:", "neg_fixed:", "nemotron:"))}
    if leak:
        raise BuildError(f"groups present in both train and dev: {sorted(leak)[:5]}")

    n_tests = check_no_exact_matches(rows, _load_tests(cfg))      # BuildError on any equal text, so a published dataset has 0
    out = out_dir or _p(cfg, "out_dir")
    if out.exists() and any(out.iterdir()):
        raise BuildError(f"{out} is not empty: datasets are immutable, bump `version` and out_dir for a new recipe")
    out.mkdir(parents=True, exist_ok=True)
    gliner_label = {**label_of, **{REPLAY_PREFIX + l: l for l in replay_labels(cfg)}}       # replay ids map to NVIDIA's own wording
    rng = random.Random(cfg["seed"] + 1)
    files = {}
    tn = cfg.get("training_negatives")
    if tn:      # labels GLiNER may use as negatives; Nemotron-sourced rows only use labels that source actually annotates (it leaves other entities untagged)
        ext_src = set(cfg.get("guard", {}).get("external_sources", []))
        full_pool = sorted(set(gliner_label.values()))
        ext_pool = sorted({gliner_label[i] for r in rows if r["source"] in ext_src for _, _, i in r["spans"]})
        groups = conflict_groups(full_pool, extra=tn.get("conflict_groups", []))
        nrng = random.Random(cfg["seed"] + 2)
    for name, part in (("train", train), ("dev", dev)):
        rng.shuffle(part)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
        gl = [to_gliner(r["text"], [(s, e, gliner_label[i]) for s, e, i in r["spans"]]) for r in part]
        if tn:                                                   # explicit conflict-free negatives
            for g, r in zip(gl, part):
                pool = ext_pool if r["source"] in ext_src else full_pool
                hint = gliner_label.get(r["group"].split(":")[0]) if r["source"] == "neg_keyword" else None    # group "first_name:t8": the keyword's entity
                hints = [hint] if hint else [gliner_label[e] for e in tn.get("source_hints", {}).get(r["source"], []) if e in gliner_label]    # labels this hard-negative source contrasts with
                g["ner_negatives"] = pick_negatives([l for *_, l in g["ner"]], pool, groups, nrng, tn["max_per_row"], hints=hints, max_total=rec.max_types)
        (out / f"{name}_gliner.json").write_text(json.dumps(gl, ensure_ascii=False), encoding="utf-8")
        files[f"{name}.jsonl"], files[f"{name}_gliner.json"] = _sha(out / f"{name}.jsonl"), _sha(out / f"{name}_gliner.json")
    repo = _p(cfg, "entities_yaml").parent
    manifest = {
        "version": cfg["version"], "built_on": date.today().isoformat(), "reference_date": cfg["reference_date"].isoformat(), "seed": cfg["seed"],
        "rows": {"train": len(train), "dev": len(dev)},
        "rows_by_source": {s: {sp: sum(1 for r in rows if r["source"] == s and r["split"] == sp) for sp in ("train", "dev")}
                           for s in sorted({r["source"] for r in rows})},
        "negative_share_train": round(neg, 4),
        "tagged_spans_train": sum(len(r["spans"]) for r in train),
        "train_rows_per_entity_min_median_max": [min(per_label.values()), sorted(per_label.values())[len(per_label) // 2], max(per_label.values())],
        "entities_covered": len(per_label), "entities_expected": len(label_of),
        "distinct_values_per_entity": n_distinct,                                   # repetition check: few values for many rows = memorising
        "distinct_values_min_median_max": [min(n_distinct.values()), sorted(n_distinct.values())[len(n_distinct) // 2], max(n_distinct.values())],
        "width_limited_entities_train_rows": {e: per_label[e] for e in cfg["width_limited_entities"]},
        "nemotron": {k: v for k, v in nem_stats.items() if k != "replay"}, "replay": nem_stats.get("replay"),
        "failures": {"generator_and_template": dict(gen_fail.most_common()), "recorder": dict(rec.fail.most_common())},
        "name_holdout": {"fraction": rec.name_holdout[0] if rec.name_holdout else None, "rows_dropped_by_source": dict(rec.holdout_drops)},
        "keyword_prefix_stripped": dict(rec.prefix_stripped), "guard_drops": dict(rec.guard_drops), "guard_test_sets": {k: str(v) for k, v in cfg["paths"]["test_sets"].items()},
        "leak_guard": {"test_rows": n_tests, "exact_text_matches": 0, "ngram_drops": sum(v for k, v in rec.guard_drops.items() if k.endswith(":shares")),
                       "value_drops": sum(v for k, v in rec.guard_drops.items() if k.endswith(":value")), "test_sets": sorted(cfg["paths"]["test_sets"])},
        "span_filters": {"spans_dropped": dict(rec.span_dropped), "rows_rejected_all_spans_filtered": {k.split(":")[0]: v for k, v in rec.fail.items() if k.endswith(":all_spans_filtered")}},
        "file_sha256": files,
        "inputs_sha256": {"config": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest(),
                          "config.yaml": _sha(_p(cfg, "entities_yaml")), "entity_templates.py": _sha(_p(cfg, "generator_module")),
                          "negatives.yaml": _sha(_p(cfg, "negatives_yaml")), "nemotron_train": _sha(_p(cfg, "nemotron_train"))},
        "masker_repo": {"commit": _git(repo, "rev-parse", "HEAD"), "branch": _git(repo, "branch", "--show-current"),
                        "dirty_files": _git(repo, "status", "--short").splitlines()},
        "tokenizer": "gliner WordsSplitter('whitespace'), same as inference",
        "model_limits": {"max_len": rec.max_len, "max_width": rec.max_width, "source": rec.limits_source},
        "training_label_cap": {"max_types": rec.max_types, "source": cfg.get("finetune_recipe")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def verify_dataset(d: Path) -> list[str]:
    """Names of files in a dataset directory whose SHA-256 differs from manifest.json (empty = intact)."""
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    return [n for n, sha in manifest["file_sha256"].items() if not (d / n).exists() or _sha(d / n) != sha]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "train/configs/dataset.yaml")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="a.b=value", help="override a config value (yaml syntax), e.g. paths.nemotron_train=/data/n.parquet")
    ap.add_argument("--verify", type=Path, default=None, help="only check a built dataset directory against its manifest.json")
    a = ap.parse_args()
    if a.verify:
        bad = verify_dataset(a.verify)
        print("dataset OK: files match manifest.json" if not bad else f"MISMATCH: {bad}")
        raise SystemExit(1 if bad else 0)
    over: dict = {}
    for item in a.set:
        key, _, val = item.partition("=")
        node = over
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    m = build(load_config(a.config, over), a.out)
    print(json.dumps({k: m[k] for k in ("version", "rows", "rows_by_source", "negative_share_train", "entities_covered", "guard_drops")}, indent=2))


if __name__ == "__main__":
    main()
