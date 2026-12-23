"""Synthetic engine (train/synth): exact offsets, determinism, window limits, contrast groups, hard negatives, value validity, no hardcoded ids.
Run: .venv/bin/python -m pytest tests/training/test_synth_engine.py -q -p no:cacheprovider"""
import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SYNTH = ROOT / "train" / "synth"
sys.path.insert(0, str(SYNTH))
sys.path.insert(0, str(ROOT))
import engine  # noqa: E402
import generate  # noqa: E402
from masker import validators as V  # noqa: E402
from values import ISO4217_AMBIGUOUS, ISO4217_CODES, Values  # noqa: E402

CAT = engine.load_catalog()
UNIVERSE = engine.entity_universe(CAT)
LOCAL_CFG = ROOT / "models" / "pii_gliner_nvidia" / "gliner_config.json"
needs_model_cfg = pytest.mark.skipif(not LOCAL_CFG.exists(), reason="limits come from the local model config; no network in tests")


@pytest.fixture(scope="module")
def limits():
    return engine.resolve_limits(CAT)[:2]


@pytest.fixture(scope="module")
def rows(limits):
    eng = engine.SynthEngine(11, limits, entities=UNIVERSE)
    return eng.generate(4)[0]


@needs_model_cfg
def test_limits_come_from_model_config_not_code(limits):
    assert limits == tuple(json.loads(LOCAL_CFG.read_text())[k] for k in ("max_len", "max_width"))


@needs_model_cfg
def test_offsets_exact_and_aligned_to_inference_tokens(rows, limits):
    core = engine._core()
    assert rows
    for r in rows:
        assert len(r["meta"]["span_text"]) == len(r["spans"])
        for (s, e, i), t in zip(r["spans"], r["meta"]["span_text"]):
            assert r["text"][s:e] == t and t == t.strip() and i
        core.to_gliner(r["text"], [tuple(s) for s in r["spans"]])          # raises if a span is off a token boundary or overlaps


def test_universe_matches_the_dataset_recipe_labels():
    """The engine must generate exactly the labels the builder recipe trains (enabled production + registry - retired),
    never an entity the builder would drop as label_not_in_recipe (e.g. enabled: false production entities). Every label with a regex rule is still trained."""
    sys.path.insert(0, str(ROOT / "train" / "dataset"))
    import build_dataset as bd
    import yaml
    cfg = bd.load_config(ROOT / "train" / "configs" / "dataset.yaml")
    label_of = {e["id"]: e["gliner_label"] for e in yaml.safe_load((ROOT / "config.yaml").read_text())["entities"] if not e.get("models") and e.get("enabled", True)}
    label_of.update({e["id"]: e["gliner_label"] for e in yaml.safe_load((ROOT / "train" / "dataset" / "data" / "new_entities.yaml").read_text())["new_entities"]})
    retired = set(CAT["engine"]["retired_entities"])
    assert set(UNIVERSE) == set(label_of) - retired
    assert "out_of_scope_entities" not in CAT["engine"]
    disabled = {e["id"] for e in yaml.safe_load((ROOT / "config.yaml").read_text())["entities"] if not e.get("enabled", True)}
    assert not (disabled & set(UNIVERSE))


@needs_model_cfg
def test_default_engine_generates_only_universe_labels(limits):
    rows = engine.SynthEngine(5, limits).generate(2)[0]
    assert rows and {i for r in rows for _, _, i in r["spans"]} <= set(UNIVERSE)


@needs_model_cfg
def test_every_entity_in_the_universe_is_written_and_generates(limits):
    assert not set(UNIVERSE) - set(CAT["entities"]), "entities without frames/values"
    eng = engine.SynthEngine(5, limits, entities=UNIVERSE)
    for e in UNIVERSE:
        p = eng.passage(e)
        assert p is not None and any(i == e for _, _, i in p.spans) or p is not None and any(u[0] == e for u in p.units), e


@needs_model_cfg
def test_determinism_by_seed(limits):
    sub = UNIVERSE[:15]
    a = engine.SynthEngine(3, limits, entities=sub).generate(3)[0]
    b = engine.SynthEngine(3, limits, entities=sub).generate(3)[0]
    c = engine.SynthEngine(4, limits, entities=sub).generate(3)[0]
    assert a == b and a != c


@needs_model_cfg
def test_rows_respect_max_len_and_use_the_window(rows, limits):
    core = engine._core()
    lens = [len(core.tokenize(r["text"])) for r in rows]
    assert max(lens) <= limits[0]
    assert max(lens) >= 0.6 * limits[0], "packing should fill windows close to max_len"
    assert any(len(r["meta"]["styles"]) > 1 for r in rows), "short passages must be packed together"


@needs_model_cfg
def test_over_long_passages_are_dropped_and_counted_not_cut(limits):
    eng = engine.SynthEngine(1, (30, limits[1]), entities=UNIVERSE[:10])    # a tiny window forces drops
    rows, stats = eng.generate(3)
    core = engine._core()
    assert all(len(core.tokenize(r["text"])) <= 30 for r in rows)
    assert stats.get("rejected:too_long", 0) > 0


@needs_model_cfg
def test_contrast_group_same_value_different_labels(limits):
    eng = engine.SynthEngine(2, limits, entities=UNIVERSE)
    g = next(x for x in CAT["contrast"]["groups"] if x["id"] == "secrets")
    seen = False
    for _ in range(40):
        ps = eng.contrast_set(g)
        if len(ps) < 2:
            continue
        mine = [[(p.text[s:e], i) for s, e, i in p.spans if i in g["members"]] for p in ps]       # person names in the layout are tagged too
        assert all(len(m) == 1 for m in mine)
        vals = {m[0][0] for m in mine}
        labels = {m[0][1] for m in mine}
        assert len(vals) == 1, "one value, different contexts"
        assert len(labels) == len(ps) >= 2 and all(p.contrast == "secrets" for p in ps)
        assert len({p.text for p in ps}) == len(ps), "contexts must differ"
        seen = True
    assert seen


@needs_model_cfg
def test_every_contrast_group_member_exists_and_has_a_cue_source():
    ids = set(CAT["entities"]) | {CAT["names"]["pseudo_member"]}
    for g in CAT["contrast"]["groups"]:
        assert set(g["members"]) <= ids, g["id"]
        assert g["shapes"] and isinstance(g["neg_cues"], list), g["id"]
        if g["id"] not in ("dates", "dates_time"):
            assert g["neg_cues"], g["id"]


@needs_model_cfg
def test_hard_negatives_carry_no_spans(limits):
    eng = engine.SynthEngine(8, limits, entities=UNIVERSE)
    n = 0
    for g in CAT["contrast"]["groups"]:
        p = eng.contrast_negative(g)
        if not g.get("neg_cues"):
            assert p is None and g["id"] in ("dates", "dates_time")
            continue
        assert p is not None and p.spans == [] and p.negative and p.units == []
        n += 1
    for _ in range(30):
        p = eng.global_negative()
        assert p is not None and p.spans == []
    assert n >= 10


def test_split_is_by_whole_template_not_first_passage(rows):
    """Every phrasing template lives in exactly one split (and no group crosses train/dev), so dev measures unseen wording."""
    seen = {}
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], set()).add(r["split"])
        for e, frame, _cue in r["meta"]["units"]:
            seen.setdefault((e, frame), set()).add(r["split"])
    assert seen and all(len(v) == 1 for v in seen.values()), [k for k, v in seen.items() if len(v) > 1][:5]
    assert all(len(v) == 1 for v in groups.values()), [k for k, v in groups.items() if len(v) > 1][:5]


@needs_model_cfg
def test_contrast_members_share_matched_untagged_context(limits):
    """Non-framed contrast members differ only in the cue: same layout, pools, optional names and noise (not just the same seed for layout)."""
    eng = engine.SynthEngine(3, limits, entities=UNIVERSE)
    g = next(x for x in CAT["contrast"]["groups"] if x["id"] == "secrets")
    prose = {s for s, spec in CAT["styles"].items() if spec["kind"] == "prose"}
    checked = 0
    for _ in range(200):
        ps = eng.contrast_set(g)
        if len(ps) < 2 or any(p.style not in prose for p in ps):
            continue
        nonframed = [p for p in ps if p.units and p.units[0][1] != p.units[0][2]]      # framed rows report the frame as cue too
        if len(nonframed) < 2 or len({p.units[0][0] for p in nonframed}) < 2:
            continue
        skels = []
        for p in nonframed:
            cue = p.units[0][2]
            value = next(p.text[s:e] for s, e, i in p.spans if i == p.units[0][0])
            t = p.text.replace(value, "<V>").replace(cue[:1].upper() + cue[1:], "<C>").replace(cue, "<C>")
            skels.append(t)
        assert len(set(skels)) == 1, skels
        checked += 1
        if checked >= 5:
            break
    assert checked >= 1, "no non-framed matched contrast set found in 200 draws"


@needs_model_cfg
def test_rows_carry_negative_passages(rows):
    assert any(r["meta"]["negative_passages"] for r in rows)


@needs_model_cfg
def test_noise_never_touches_tagged_values(limits):
    eng = engine.SynthEngine(9, limits, entities=UNIVERSE)
    eng.cat["noise"].update(upper=0.5, lower=0.5, typo=1.0, unicode=1.0, double_space=1.0, linebreak=1.0)   # maximal noise
    rows, _ = eng.generate(2)
    for r in rows:
        for (s, e, _), t in zip(r["spans"], r["meta"]["span_text"]):
            assert r["text"][s:e] == t
    # case noise would change a value like "Wi-Fi"; spans equal stored value text only if tagged text was untouched: check values keep their case mix
    assert any(re.search(r"[A-Z]", t) and re.search(r"[a-z]", t) for r in rows for t in r["meta"]["span_text"])


def test_variety_floor_in_the_data_files():
    assert len(CAT["domains"]) >= 12 and len(CAT["styles"]) >= 8
    assert len(CAT["forms"]["prose"]) >= 25
    thin = {e: (len(s["cues"]), len(s["frames"])) for e, s in CAT["entities"].items() if len(s["cues"]) < 6 or len(s["cues"]) + len(s["frames"]) < 10}
    assert not thin, thin
    assert all(len(s["frames"]) >= 4 for s in CAT["entities"].values())
    kinds = {s["kind"] for s in CAT["styles"].values()}
    assert kinds == {"prose", "kv", "record"}


def test_no_entity_id_is_hardcoded_in_python_sources():
    import yaml
    ids = {x["id"] for x in yaml.safe_load((ROOT / "config.yaml").read_text())["entities"]}
    ids |= {x["id"] for x in yaml.safe_load((ROOT / "train/dataset/data/new_entities.yaml").read_text())["new_entities"]}
    for f in ("engine.py", "values.py", "preflight.py", "generate.py"):
        src = (SYNTH / f).read_text(encoding="utf-8")
        hits = [i for i in ids if re.search(r"""["']%s["']""" % re.escape(i), src)]
        assert not hits, (f, hits)


@pytest.mark.parametrize("pattern,check", [
    ("<fn:luhn;16;4>", lambda v: V.luhn(re.sub(r"\D", "", v)) and len(v) == 16),
    ("<fn:luhn;16;51|52;space>", lambda v: V.luhn(re.sub(r"\D", "", v)) and v.count(" ") == 3),
    ("<fn:luhn;15;34|37;dash>", lambda v: V.luhn(re.sub(r"\D", "", v)) and len(re.sub(r"\D", "", v)) == 15),
    ("<fn:vin>", V.vin), ("<fn:aba>", V.aba), ("<fn:cpf>", V.cpf), ("<fn:luhn_hw15>", lambda v: V.imei(re.sub(r"\D", "", v))),
    ("<fn:us_nine_digit>", lambda v: len(re.sub(r"\D", "", v)) == 9),
])
def test_checksum_valid_values(pattern, check):
    vals = Values(random.Random(0), CAT["pools"], CAT["engine"]["date_ranges"], engine.dt.date(2026, 12, 7), ["en_US"], CAT["engine"]["iban_locales"])
    for _ in range(200):
        v = vals.expand(pattern)
        assert check(v), v


def test_dea_npi_and_cnpj_checksums():
    vals = Values(random.Random(1), CAT["pools"], CAT["engine"]["date_ranges"], engine.dt.date(2026, 12, 7), ["en_US"], CAT["engine"]["iban_locales"])
    for _ in range(100):
        d = vals.expand("<fn:dea>")
        n = [int(c) for c in d[2:]]
        assert (n[0] + n[2] + n[4] + 2 * (n[1] + n[3] + n[5])) % 10 == n[6]
        assert V.luhn("80840" + vals.expand("<fn:npi>"))
        c = re.sub(r"\D", "", vals.expand("<fn:cnpj>"))
        assert len(c) == 14


def test_value_dsl_rejects_unknown_tokens_and_deep_nesting():
    vals = Values(random.Random(1), {"a": ["<pool:a>"]}, {}, engine.dt.date(2026, 1, 1), ["en_US"])
    with pytest.raises(ValueError):
        vals.expand("<nope:1>")
    with pytest.raises(ValueError):
        vals.expand("<pool:a>")


@needs_model_cfg
def test_cli_writes_jsonl_and_manifest_and_refuses_a_used_directory(tmp_path, capsys):
    out = tmp_path / "ds"
    assert generate.main(["--seed", "5", "--rows-per-entity", "1", "--out", str(out), "--entities", ",".join(UNIVERSE[:6])]) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["seed"] == 5 and m["masker_repo_commit"] and m["config_sha256"] and m["model_limits"]["max_len"] and m["rows"] > 0
    assert len((out / "synth.jsonl").read_text().splitlines()) == m["rows"]
    assert generate.main(["--seed", "5", "--rows-per-entity", "1", "--out", str(out)]) == 2


def test_faker_output_is_reproducible_across_hash_seeds(tmp_path):
    """Same seed must give the same dataset in any process. Faker providers that iterate a set differ with PYTHONHASHSEED; they are listed in
    engine.yaml faker_deny. This test runs every (method, locale) pair used by the yaml in two processes and fails on any new offender."""
    import os
    import subprocess
    script = tmp_path / "probe.py"
    script.write_text(
        "import sys, re, glob, json, yaml\n"
        "from faker import Faker\n"
        f"D = {str(SYNTH / 'data')!r}\n"
        "eng = yaml.safe_load(open(D + '/engine.yaml')); names = yaml.safe_load(open(D + '/names.yaml'))\n"
        "txt = ''.join(open(f).read() for f in glob.glob(D + '/**/*.yaml', recursive=True))\n"
        "default = set(eng['faker_locales']) | set(names['locales']); pairs = set((m, l) for m in ('first_name', 'last_name') for l in default)\n"
        "for m in re.finditer(r'<faker:([a-z_0-9]+)(?:;([^;>]*))?', txt):\n"
        "    for l in (m.group(2).split('|') if m.group(2) else default):\n"
        "        pairs.add((m.group(1), l))\n"
        "out = {}\n"
        "for meth, l in sorted(pairs):\n"
        "    if f'{meth}/{l}' in eng['faker_deny']:\n"
        "        continue\n"
        "    f = Faker(l); f.seed_instance(3)\n"
        "    out[meth + '|' + l] = [str(getattr(f, meth)()) for _ in range(40)]\n"
        "print(json.dumps(out))\n")
    outs = []
    for seed in ("1", "2"):
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed})
        assert r.returncode == 0, r.stderr[-500:]
        outs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    assert [k for k in outs[0] if outs[0][k] != outs[1][k]] == []


@needs_model_cfg
def test_dataset_is_identical_across_processes_with_different_hash_seeds(tmp_path):
    import os
    import subprocess
    digests = []
    for h in ("1", "2"):
        out = tmp_path / f"d{h}"
        r = subprocess.run([sys.executable, str(SYNTH / "generate.py"), "--seed", "9", "--rows-per-entity", "2", "--out", str(out),
                            "--entities", ",".join(UNIVERSE)], capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": h})
        assert r.returncode == 0, r.stderr[-500:]
        digests.append(json.loads((out / "manifest.json").read_text())["file_sha256"]["synth.jsonl"])
    assert digests[0] == digests[1]


def test_money_values_use_real_iso_4217_codes():
    """Training money values draw on every real currency code (iso4217_codes.txt), not a few prefixes; a code that is also a word
    (iso4217_ambiguous.txt: ALL, TOP, TRY ...) appears only with a money-like amount."""
    import datetime as dt
    v = Values(random.Random(3), CAT["pools"], {}, dt.date(2026, 1, 1), ["en_US"])
    vals = [v.fns["money"]([]) for _ in range(4000)]
    codes = {m.group(1) for x in vals for m in [re.search(r"\b([A-Z]{3})\b", x)] if m}
    assert len(codes) > 60 and codes <= ISO4217_CODES
    assert codes & ISO4217_AMBIGUOUS


def test_held_out_names_never_reach_training_rows(limits):
    """A share of first and last names (by a stable hash of the value) is kept for the unseen-name test and never written into training data,
    so 'trained on Sai Teja, tested on Surya Teja' measures generalisation, not memory."""
    frac = CAT["engine"]["name_holdout_fraction"]
    assert 0 < frac < 0.5
    assert engine.value_held_out("Surya", frac) == engine.value_held_out("Surya", frac)          # stable
    sample = [f"name{i}" for i in range(20000)]
    share = sum(engine.value_held_out(v, frac) for v in sample) / len(sample)
    assert abs(share - frac) < 0.02
    e = engine.SynthEngine(11, limits, entities=UNIVERSE)
    parts = [e._name_parts() for _ in range(3000)]
    assert not any(engine.value_held_out(f.split()[0], frac) or engine.value_held_out(l, frac) for f, l in parts)
