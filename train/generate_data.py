"""Makes the training dataset: whole messages written with blanks -> filled with fake values, labelled, checked -> one dataset folder.

  python train/generate_data.py                               # only check the messages and write train/data/preview.html to read them
  python train/generate_data.py --out train/data/train_v4     # build the dataset (a new folder; needs MASKER_EVAL_DIR, the sealed test set)

One message (train/content/messages/*.yaml):
  id, author, family (chat | document | short), field, type, aims (which model mistakes it targets), text; optional: plain (ordinary numbers that are not private), not_here (entities the model must learn are not in it), copies (rows to make, each with new values)
A file is a list of messages, or `shared:` fields for all of them plus `messages:` (see old_templates.yaml).
Blanks are `{entity_id}` or `{entity_id:tag}`. The same blank gives the same value; person blanks with the same tag belong to one person.
A tag that ends in _f or _m gives that person a woman's or a man's first name: `{person_name:mother_f}`.
`{entity_id=value}`: the writer picks the value. Use it when the value must fit the story (age, dose, job title, times in order).
"""
from __future__ import annotations

import argparse
import collections
import functools
import datetime as dt
import hashlib
import html
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from checks import Guard, SpanAlignmentError, clean_row, held_out, load_tests, pick_negatives, to_gliner  # noqa: E402
from values import Values  # noqa: E402

CONFIG = HERE / "configs" / "dataset.yaml"
BLANK = re.compile(r"\{([a-z][a-z0-9_]*)(?::(\w+))?(?:=([^{}\n]+))?\}")
FIELDS = {"id", "author", "family", "field", "type", "aims", "text"}
SAMPLES = 3                                                    # rows per earlier source shown on the page


def _yaml(path: Path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))      # the C reader is about 10 times faster


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entity_labels() -> dict[str, str]:
    """entity id -> the words the model is asked with, for every entity the service knows (entities_config.yaml)."""
    return {e["id"]: e["gliner_label"] for e in _yaml(ROOT / "entities_config.yaml")["entities"] if e.get("enabled", True)}


@functools.cache
def _always() -> list[tuple[str, re.Pattern]]:
    """(entity, pattern) for the values that are always labelled, from content/always_label.yaml."""
    from faker.providers.address.en import Provider
    spec, out = _yaml(HERE / "content/always_label.yaml"), []
    for rule in spec["rules"]:
        rx = rule["match"]
        if "faker" in rule:
            names = {n for n in getattr(Provider, rule["faker"]) if "(" not in n} | set(rule["also"])
            rx = rx.replace("<names>", "(?:" + "|".join(sorted(map(re.escape, names - set(rule["not"])), key=len, reverse=True)) + ")")
        while part := re.search("<(" + "|".join(spec["parts"]) + ")>", rx):
            rx = rx.replace(part[0], spec["parts"][part[1]])
        out.append((rule["entity"], re.compile(rx)))
    return out


def unlabelled(text: str, spans: list) -> list[tuple[int, int, str]]:
    """Dates, prices, countries and US zip codes in the text that no span covers."""
    taken, new = [(s, e) for s, e, *_ in spans], []
    for entity, rx in _always():
        for m in rx.finditer(text):
            if not any(s < m.end() and m.start() < e for s, e in taken):
                at = m.span("value") if "value" in rx.groupindex else m.span()
                taken.append(at)
                new.append((*at, entity))
    return sorted(new)


@functools.cache
def _jobs() -> dict:
    return _yaml(HERE / "content/job_words.yaml")


def job_of_a_person(text: str, s: int, e: int, names: list[tuple[int, int]]) -> bool:
    """Does the text tie the job word at s:e to a person (content/job_words.yaml)? `names` are the places of the names in the text."""
    j = _jobs()
    if re.fullmatch(j["not_jobs"], text[s:e]):
        return False
    a = text.rfind("\n", 0, s) + 1
    b = text.find("\n", e) if "\n" in text[e:] else len(text)
    if any(re.search(rx, text[max(0, s - 200):s]) for rx in j["before"]):
        return True
    near = [(x, y) for x, y in names if a <= x and y <= b]
    if any(re.fullmatch(j["between"], text[y:s] if y <= s else text[e:x]) for x, y in near if y <= s or x >= e):
        return True
    return bool(near and re.search(j["cell"] + r"\W*$", text[a:s]) and re.match(r"\W*" + j["cell"], text[e:b]))


def model_limits(cfg: dict) -> dict:
    path = ROOT / cfg["model_config"]
    if not path.is_file():
        raise SystemExit(f"{path} not found: put the model there first, its limits decide which rows fit")
    return json.loads(path.read_text(encoding="utf-8"))


def load_messages(folder: Path = HERE / "content" / "messages") -> list[dict]:
    msgs = []
    for f in sorted(folder.glob("*.yaml")):
        d = _yaml(f)                                            # a list of messages, or {shared: fields for all of them, messages: [...]}
        msgs += d if isinstance(d, list) else [{**d["shared"], **m} for m in d["messages"]]
    for m in msgs:
        if missing := FIELDS - m.keys():
            raise ValueError(f"message {m.get('id')}: missing {sorted(missing)}")
    if twice := [i for i, n in collections.Counter(m["id"] for m in msgs).items() if n > 1]:
        raise ValueError(f"message ids used twice: {twice}")
    return msgs


def _phrases(text: str) -> set[tuple]:
    words = re.findall(r"[a-z0-9_']+", BLANK.sub(" _ ", text).lower())
    return {tuple(words[i:i + 3]) for i in range(max(1, len(words) - 2))}


class Builder:
    """Messages with blanks -> labelled rows. A bad message is refused with its reason, never repaired silently."""

    def __init__(self, tests: list, cfg: dict | None = None):
        cfg = cfg or _yaml(CONFIG)
        self.seed, self.s, self.limits = cfg["seed"], cfg["messages"], model_limits(cfg)
        self.guard = Guard(tests, **cfg["guard"])
        v = _yaml(HERE / "content" / "values.yaml")
        self.entities, self.names = v["entities"], v["names"]
        self.vals = Values(random.Random(self.seed), v["pools"], v["date_ranges"], v["reference_date"], v["faker_locales"], v["iban_locales"], v["faker_deny"])
        self.known = set(self.entities) | set(self.s["person_blanks"])

    # ---------- fake values ----------
    def value(self, eid: str, rng: random.Random) -> str:
        spec = self.entities[eid]
        items, cases = (spec, {}) if isinstance(spec, list) else (spec["values"], spec["case_variants"])
        item = rng.choices(items, [1.0 if isinstance(i, str) else i.get("w", 1) for i in items])[0]
        v = self.vals.expand(item if isinstance(item, str) else item["p"])
        for case, rate in cases.items():
            if rng.random() < rate:
                return getattr(v, case)()
        return v

    def _person(self, tag: str, rng: random.Random) -> tuple[str, str]:
        fake = self.vals.faker(rng.choice(self.names["locales"]))
        first = fake.first_name_female if tag.endswith("_f") else fake.first_name_male if tag.endswith("_m") else fake.first_name

        def draw(make) -> str:
            return next(x for x in (make() for _ in range(200)) if not held_out(x, self.names["holdout_fraction"]))
        return draw(lambda: first().split()[0]), draw(fake.last_name)

    def _blank(self, eid: str, tag: str, rng: random.Random, people: dict) -> str:
        if eid not in self.s["person_blanks"]:
            return self.value(eid, rng)
        if tag not in people:
            people[tag] = self._person(tag, rng)
        first, last = people[tag]
        plain = [re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", x).lower()) for x in (first, last)]
        if eid == "email_address":
            return f"{plain[0]}{rng.choice(['.', '_', ''])}{plain[1]}@{self.value(eid, rng).rsplit('@', 1)[1]}"
        if eid == "username":
            return f"{plain[0][:1]}{plain[1]}{rng.randint(1, 99)}"
        return {"first_name": first, "last_name": last}.get(eid, f"{first} {last}")

    def _fill(self, m: dict, attempt: int) -> tuple[str, list]:
        rng, people, values = random.Random(f"{self.seed}:{m['id']}:{attempt}"), {}, {}
        self.vals.use(rng)
        out, spans, pos, last = [], [], 0, 0
        for b in BLANK.finditer(m["text"]):
            if b.groups() not in values:
                values[b.groups()] = b[3] or self._blank(b[1], b[2] or "", rng, people)
            lit, v = m["text"][last:b.start()], values[b.groups()]
            spans.append((pos + len(lit), pos + len(lit) + len(v), b[1]))
            out += [lit, v]
            pos, last = pos + len(lit) + len(v), b.end()
        return "".join(out) + m["text"][last:], spans

    # ---------- checks ----------
    def _row(self, m: dict) -> dict | str:
        """The labelled row, or the reason the message is refused. A random value that does not fit (a test set has it, or it is too long) is drawn again."""
        for attempt in range(self.s["attempts"]):
            row = self._try(m, attempt)
            if isinstance(row, dict):
                break
        return row

    def _try(self, m: dict, attempt: int) -> dict | str:
        if unknown := {b[1] for b in BLANK.finditer(m["text"])} - self.known:
            return f"unknown blank {sorted(unknown)}"
        ordinary = BLANK.sub(" ", m["text"])
        for p in m.get("plain", []):
            ordinary = ordinary.replace(str(p), " ")
        if hit := re.search(self.s["looks_private"], ordinary):
            return f"{hit[0]!r} looks private: make it a blank, or list it under `plain`"
        cleaned = clean_row(*self._fill(m, attempt))
        if cleaned is None:
            return "a value changes when the text is cleaned"
        text, spans = cleaned
        if open_values := unlabelled(text, spans):
            return f"{text[slice(*open_values[0][:2])]!r} is always labelled: write it as {{{open_values[0][2]}={text[slice(*open_values[0][:2])]}}}"
        if len(text) > self.s["max_chars"]:
            return f"longer than the {self.s['max_chars']} characters the model reads at a time"
        try:
            g = to_gliner(text, spans)
        except SpanAlignmentError as e:
            return str(e)
        if len(g["tokenized_text"]) > self.limits["max_len"] or any(b - a >= self.limits["max_width"] for a, b, _ in g["ner"]):
            return "longer than the model's word limits"
        chosen = {b[3] for b in BLANK.finditer(m["text"])}           # ordinary words picked by the writer, not identifiers that can leak
        if why := self.guard.reason(text, [v for s, e, _ in spans if (v := text[s:e]) not in chosen]):
            return f"too close to the test data: {why}"
        split = "dev" if held_out(m["id"], self.s["dev_share"]) else "train"
        return {**{k: m[k] for k in ("id", "author", "family", "field", "type", "aims")}, "source": "message", "split": split, "text": text, "spans": [list(s) for s in spans], **({"not_here": m["not_here"]} if "not_here" in m else {})}

    def build(self, msgs: list[dict]) -> tuple[list[dict], list[dict]]:
        rows, refused, kept, seen_in = [], [], {}, collections.defaultdict(list)
        for m in msgs:
            ph, row = _phrases(m["text"]), self._row(m)
            common = collections.Counter(i for p in ph for i in seen_in[p])                 # only messages that share a phrase can be similar
            twin = next((i for i, n in common.items() if n / (len(ph) + kept[i] - n) > self.s["max_similarity"]), None)
            if isinstance(row, dict) and twin:
                row = f"too similar to {twin}"
            if isinstance(row, str):
                refused.append({"id": m["id"], "why": row})
            else:
                rows.append(row)
                for n in range(2, m.get("copies", self.s.get("copies", {}).get(m["family"], 1)) + 1):
                    extra = self._row({**m, "id": f"{m['id']}-{n}"})
                    if isinstance(extra, dict) and extra["text"] not in {x["text"] for x in rows[-n:]}:      # a message with only fixed values gives the same text again
                        rows.append({**extra, "split": row["split"]})
                kept[m["id"]] = len(ph)
                for p in ph:
                    seen_in[p].append(m["id"])
        return rows, refused


# ---------- the dataset folder ----------
def correct(r: dict, g: dict, fixes: list[dict], label: dict[str, str]) -> tuple[dict, dict]:
    """One earlier row with the `corrections` of the settings and its missing labels (always_label.yaml); a row that needs none comes back as it is."""
    text, spans = r["text"], []
    old = sorted(r["spans"])
    names, shift, general = [x for *_, x in sorted(g["ner"])], 0, []
    people = [(s, e) for s, e, i in old if i in _jobs()["names"]]
    for k, (s, e, i) in enumerate(old):
        if i == _jobs()["entity"] and not job_of_a_person(text, s + shift, e + shift, [(a + shift, b + shift) for a, b in people]):
            general.append(k)
        s, e = s + shift, e + shift
        for f in fixes:
            m = re.match(f["match"], text[s:e]) if i in f["entities"] and re.search(f.get("after", ""), text[:s]) else None
            if m and "becomes" in f:
                i = f["becomes"]
                names[k] = label[i]
            elif m and re.search(rf"(?i)\b{re.escape(m[0][:f.get('if_named', 0)])}", text[:s] if "if_named" in f else m[0]):
                text = text[:s] + text[s + len(m[0]):]
                e, shift = e - len(m[0]), shift - len(m[0])
        spans.append([s, e, i])
    dropped = {names[k] for k in general}
    spans, names = ([x for k, x in enumerate(part) if k not in general] for part in (spans, names))
    if dropped and not any(i == _jobs()["entity"] for *_, i in spans):
        dropped.add(label[_jobs()["entity"]])                # the words the service asks with
    else:
        dropped = set()
    for s, e, i in unlabelled(text, spans):
        try:
            to_gliner(text, [(s, e, i)])
        except SpanAlignmentError:             # part of a longer word: the model cannot be shown it
            continue
        spans.append([s, e, i])
        names.append(label[i])
    if text == r["text"] and spans == old:
        return r, g
    new = to_gliner(text, [(s, e, n) for (s, e, _), n in zip(spans, names, strict=True)])
    return {**r, "text": text, "spans": sorted(spans)}, {**new, "ner_negatives": [n for n in [*sorted(dropped), *(x for x in g["ner_negatives"] if x not in dropped)] if n not in names]}


def truthful(g: dict, same_meaning: dict[str, list[str]], label: dict[str, str]) -> dict:
    """The record without 'not here' labels that are another name for something the row holds (the base model's own names and ours)."""
    here, wrong = {n for *_, n in g["ner"]}, set()
    for theirs, ids in same_meaning.items():
        ours = {label[i] for i in ids}
        wrong |= ours if theirs in here else set()
        wrong |= {theirs} if ours & here else set()
    return {**g, "ner_negatives": [n for n in g["ner_negatives"] if n not in wrong]}


def more_kinds(r: dict, g: dict, cfg: dict, label: dict[str, str], most: int, rng: random.Random) -> dict:
    """The record of a fully labelled source with 'not here' labels up to the model's limit; any other record as it is (a value there may have no label)."""
    if r["source"] not in cfg["fully_labelled"]:
        return g
    here, same = [n for *_, n in g["ner"]], [[label[e] for e in group] for group in cfg["same"]]
    more = pick_negatives(here, list(label.values()), same, rng, cfg["max_per_row"], most, fill=True)
    return {**g, "ner_negatives": list(dict.fromkeys([*g["ner_negatives"], *more]))[:most - len(set(here))]}


def limit_templates(pairs: list[tuple[dict, dict]], most: int) -> list[tuple[dict, dict]]:
    """At most `most` rows of one source that differ only in their values and digits; the first ones are kept."""
    seen, out = collections.Counter(), []
    for r, g in pairs:
        text, last = "", 0
        for s, e, i in sorted(r["spans"]):
            if s >= last:
                text, last = f"{text}{r['text'][last:s]}<{i}>", e
        key = (r["source"], re.sub(r"\d+", "0", text + r["text"][last:]))
        seen[key] += 1
        if seen[key] <= most:
            out.append((r, g))
    return out


def load_earlier(cfg: dict) -> list[tuple[dict, dict]]:
    """(readable row, model record) pairs of the earlier dataset, with the corrections of the settings. Its files must still match its manifest."""
    folder, out = ROOT / cfg["earlier_rows"]["folder"], []
    if not (folder / "manifest.json").is_file():
        raise SystemExit(f"earlier dataset not found: {folder} (change `earlier_rows` in {CONFIG.name})")
    for name, sha in json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["file_sha256"].items():
        if _sha(folder / name) != sha:
            raise SystemExit(f"{folder / name} was changed after it was built")
    for split in ("train", "dev"):
        rows = [json.loads(line) for line in (folder / f"{split}.jsonl").open(encoding="utf-8")]
        out += zip(rows, json.loads((folder / f"{split}_gliner.json").read_text(encoding="utf-8")), strict=True)
    skip = set(cfg["earlier_rows"]["leave_out"])
    if unknown := skip - {r["source"] for r, _ in out}:
        raise SystemExit(f"earlier_rows.leave_out: no such rows {sorted(unknown)}")
    fixes, label = cfg["earlier_rows"].get("corrections", []), entity_labels()
    pairs = [correct(r, g, fixes, label) for r, g in out if r["source"] not in skip]
    pairs = [(r, truthful(g, cfg["negatives"].get("same_meaning", {}), label)) for r, g in pairs]
    most = model_limits(cfg)["max_types"]
    pairs = [(r, {**g, "ner_negatives": g["ner_negatives"][:most - len({n for *_, n in g["ner"]})]}) for r, g in pairs]
    return limit_templates(pairs, cfg["earlier_rows"].get("max_per_template", len(pairs)))


def write_dataset(out: Path, rows: list[dict], refused: list[dict], cfg: dict) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a dataset is never changed, use a new folder")
    label, limits, rng = entity_labels(), model_limits(cfg), random.Random(cfg["seed"])
    same = [[label[e] for e in group] for group in cfg["negatives"]["same"]]
    pairs = [(r, more_kinds(r, g, cfg["negatives"], label, limits["max_types"], rng)) for r, g in load_earlier(cfg)]
    earlier = [r for r, _ in pairs]
    for r in rows:
        g = to_gliner(r["text"], [(s, e, label[i]) for s, e, i in r["spans"]])
        g["ner_negatives"] = pick_negatives([x for *_, x in g["ner"]], list(label.values()), same, rng, cfg["negatives"]["max_per_row"], limits["max_types"], fill=r["source"] in cfg["negatives"]["fully_labelled"])
        g["ner_negatives"] = list(dict.fromkeys([label[i] for i in r.get("not_here", [])] + g["ner_negatives"]))[:limits["max_types"] - len({x for *_, x in g["ner"]})]
        pairs.append((r, g))
    rng.shuffle(pairs)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        part = [(r, g) for r, g in pairs if r["split"] == split]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in part), encoding="utf-8")
        (out / f"{split}_gliner.json").write_text(json.dumps([g for _, g in part], ensure_ascii=False), encoding="utf-8")
    (out / "index.html").write_text(page(rows, refused, earlier), encoding="utf-8")
    manifest = {
        "version": out.name, "built_on": dt.date.today().isoformat(), "seed": cfg["seed"], "earlier_rows": cfg["earlier_rows"],
        "rows": {s: sum(r["split"] == s for r, _ in pairs) for s in ("train", "dev")},
        "rows_by_source": dict(collections.Counter(r["source"] for r, _ in pairs).most_common()),
        "file_sha256": {n: _sha(out / n) for n in ("train.jsonl", "train_gliner.json", "dev.jsonl", "dev_gliner.json")},
        "inputs_sha256": {str(p.relative_to(ROOT)): _sha(p) for p in [CONFIG, *sorted((HERE / "content").rglob("*.yaml"))]},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# ---------- the page ----------
def page(rows: list[dict], refused: list[dict], earlier: list[dict] = ()) -> str:
    """One self-contained page to read the dataset: every message with its labels marked, a few earlier rows of each kind, and what each entity has."""
    esc, new, old = html.escape, collections.Counter(l for r in rows for *_, l in r["spans"]), collections.Counter(l for r in earlier for *_, l in r["spans"])
    kinds, cards, samples = collections.Counter(r["source"] for r in earlier), [], collections.Counter()
    show = list(rows)
    for r in earlier:
        samples[r["source"]] += 1
        if samples[r["source"]] <= SAMPLES:
            show.append(r)
    for r in show:
        body, last = "", 0
        for s, e, label in sorted(r["spans"]):
            body += esc(r["text"][last:s]) + f"<mark>{esc(r['text'][s:e])}<b>{esc(label)}</b></mark>"
            last = e
        mine = r["source"] == "message"
        title = f"{r['field']} · {r['type']}" if mine else f"Earlier row · {r['source']}"
        about = f"{r['id']} · by {r['author']}" if mine else r["id"]
        teaches = f"<p>Teaches: {esc('; '.join(r['aims']))}</p>" if mine else ""
        cards.append(f"<article data-f='{esc(r['family'] if mine else 'earlier')}'><header><strong>{esc(title)}</strong> <span>{esc(about)} · {len(r['text'])} characters</span>{teaches}</header>"
                     f"<pre>{body + esc(r['text'][last:])}</pre></article>")
    table = "".join(f"<tr><td>{esc(e)}<td>{new[e]}<td>{old[e]}" for e in sorted(entity_labels(), key=lambda e: (-new[e], old[e], e)))
    sources = "".join(f"<tr><td>{esc(k)}<td>{n}" for k, n in kinds.most_common()) or "<tr><td>None in this preview<td>"
    bad = "".join(f"<li>{esc(x['id'])}: {esc(x['why'])}" for x in refused) or "<li>None"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Training dataset</title>
<style>body{{font:16px/1.5 system-ui;margin:0 auto;max-width:900px;padding:24px;color:#1b1f24;background:#fff}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 ui-monospace,monospace;margin:0}}
article{{border-top:1px solid #d5dae0;padding:20px 0}}header span,header p{{color:#59636e;font-size:14px}}header p{{margin:2px 0 10px}}mark{{background:#fff0b8;padding:1px 3px;border-radius:3px}}
mark b{{font:600 11px system-ui;color:#7a4b00;margin-left:5px}}input,select{{font:inherit;padding:8px;margin-right:8px}}td,th{{text-align:left;padding:3px 18px 3px 0}}</style>
<h1>Training dataset</h1><p>{len(rows)} full messages with {sum(new.values())} labelled values, and {len(earlier)} earlier rows. Everything written for this dataset is fake.</p>
<label>Search <input id="q" placeholder="case_number, hospital"></label><label>Show <select id="f"><option value="">All</option><option value="chat">Chats</option><option value="document">Documents</option><option value="short">Short lines (old templates)</option><option value="earlier">Earlier rows (samples)</option></select></label>
<details><summary>What each entity has</summary><table><tr><th>Entity<th>In messages<th>In earlier rows</tr>{table}</table></details><details><summary>Earlier rows by kind</summary><table>{sources}</table></details><details><summary>Refused messages ({len(refused)})</summary><ul>{bad}</ul></details>
{''.join(cards)}<script>const q=document.getElementById('q'),f=document.getElementById('f'),go=()=>document.querySelectorAll('article').forEach(a=>a.hidden=!(a.textContent.toLowerCase().includes(q.value.toLowerCase())&&(!f.value||a.dataset.f==f.value)));q.oninput=f.onchange=go</script></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="new dataset folder; without it only the messages are checked")
    out, cfg = ap.parse_args().out, _yaml(CONFIG)
    # A preview without the sealed set still works for a writer who does not have it; a dataset is never built that way.
    rows, refused = Builder(load_tests(cfg["test_sets"]) if out else [], cfg).build(load_messages())
    for x in refused:
        print(f"  refused {x['id']}: {x['why']}")
    if out:
        m = write_dataset(out, rows, refused, cfg)
        print(f"{len(rows)} messages + {sum(m['rows'].values()) - len(rows)} earlier rows -> {out} (train {m['rows']['train']}, dev {m['rows']['dev']})")
    else:
        preview = HERE / "data" / "preview.html"
        preview.parent.mkdir(exist_ok=True)
        preview.write_text(page(rows, refused), encoding="utf-8")
        print(f"{len(rows)} messages kept, {len(refused)} refused -> {preview} (not compared with the test sets; --out does that)")


if __name__ == "__main__":
    main()
