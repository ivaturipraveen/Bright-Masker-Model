"""TEST TOOL (never imported by the service): times every regex with the SAME engine as production (stdlib `re`) on adversarial text.
Run as a subprocess by tests/unit/test_pattern_linear_time.py, which kills it after a test-only limit: a runaway pattern then names itself
(the last `BEGIN` line) instead of hanging CI. This is not a request-path timeout.
usage: pattern_timing_worker.py <first> <step> [yaml|presidio|all] [id,id,...]   -> prints `BEGIN id family` / `RES id seconds-per-size` lines.

Uses `re._parser` (private API, stable since 3.11) to read the classes and literals a pattern can match; tests/unit/test_pattern_lints.py
pins the Python version it was written for and fails loudly when the parser changes."""
import json
import re
import sys
import time
from pathlib import Path
from re import _constants as C
from re import _parser as P

import yaml

ROOT = Path(__file__).resolve().parents[1]
SIZES = (1000, 4000, 20000)
# word + separator, digits + separator, mixed: the families that exposed signature#3 (`Abc.`), card_last4#5 (`***...* `)
FIXED = ["Abc.", "ab-", "a b ", "AB_", "12 ", "1-", "A1.", "*" * 255 + " ", "a", "A", "1", " ", "-"]


def blocks(tree, out):
    for op, av in getattr(tree, "data", tree):
        if op == C.LITERAL:
            out.add(chr(av))
        elif op == C.IN:
            for o, a in av:
                if o == C.LITERAL:
                    out.add(chr(a))
                elif o == C.RANGE:
                    out.update((chr(a[0]), chr((a[0] + a[1]) // 2)))
                elif o == C.CATEGORY:
                    out.add({C.CATEGORY_DIGIT: "1", C.CATEGORY_SPACE: " "}.get(a, "a"))
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT, C.POSSESSIVE_REPEAT):
            blocks(av[2], out)
        elif op == C.ATOMIC_GROUP:
            blocks(av, out)
        elif op == C.SUBPATTERN:
            blocks(av[-1], out)
        elif op == C.BRANCH:
            for b in av[1]:
                blocks(b, out)
        elif op in (C.ASSERT, C.ASSERT_NOT):
            blocks(av[1], out)
        elif op == C.GROUPREF_EXISTS:
            for b in av[1:]:
                if b is not None:
                    blocks(b, out)
        elif op == C.ANY:
            out.add("a")


def yaml_patterns():
    for path in (ROOT / "entities_config.yaml", ROOT / "entities_extra_nvidia.yaml"):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        default = (doc.get("global") or {}).get("pattern_case", "insensitive")
        for e in doc["entities"]:
            for i, p in enumerate(e.get("patterns", [])):
                rx, case = (p, None) if isinstance(p, str) else (p["regex"], p.get("case"))
                flags = re.M | (0 if (case or default) == "sensitive" else re.I)
                yield f"{e['id']}#{i}", rx, flags


def presidio_patterns():
    from presidio_analyzer import RecognizerRegistry
    reg = RecognizerRegistry()
    reg.load_predefined_recognizers()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import AppConfig, Config
    used = set(AppConfig(settings=Config()).presidio_entity_map)         # PatternLayer asks Presidio for these types only (BM-183)
    for rec in reg.recognizers:
        if not used & set(rec.supported_entities):
            continue
        for i, pat in enumerate(getattr(rec, "patterns", None) or []):
            yield f"presidio:{type(rec).__name__}#{i}", pat.regex, re.DOTALL | re.MULTILINE | re.IGNORECASE   # PatternRecognizer's own flags


def all_patterns(source="all"):
    if source in ("all", "yaml"):
        yield from yaml_patterns()
    if source in ("all", "presidio"):
        yield from presidio_patterns()


def families(rx, flags):
    found: set[str] = set()
    blocks(P.parse(rx, flags), found)
    fams = list(FIXED)
    for c in sorted(b for b in found if b != "\r")[:10]:
        fams += [c, c + " ", "A" + c]
    for w in re.findall(r"[A-Za-z]{3,}", rx)[:8]:          # the pattern's own keywords: runs like `eyJ1eyJ1` or `Apt-Apt-` (R2-7)
        fams += [w + "1", w + "-", w + " "]
    return list(dict.fromkeys(fams))


def main(first, step, source, only=None):
    for n, (pid, rx, flags) in enumerate(all_patterns(source)):
        if n % step != first or (only and pid not in only):
            continue
        compiled = re.compile(rx, flags)
        slowest = (0.0, "", [])          # largest time at the biggest size
        growth = (0.0, "", [])           # worst growth of 20K over 4K (5x the text: linear ~5, quadratic ~25), ignoring noise below 20 ms
        for fam in families(rx, flags):
            print(f"BEGIN {pid} {fam[:12]!r}", flush=True)
            ts = []
            for size in SIZES:
                text = (fam * (size // len(fam) + 1))[:size]
                t0 = time.perf_counter()
                for _ in compiled.finditer(text):
                    pass
                ts.append(time.perf_counter() - t0)
            slowest = max(slowest, (ts[-1], fam, ts), key=lambda w: w[0])
            growth = max(growth, (ts[2] / ts[1] if ts[1] > 0.02 else 0.0, fam, ts), key=lambda w: w[0])
        print("RES " + json.dumps({"id": pid, "slowest": [slowest[1][:12], slowest[2]], "growth": [growth[1][:12], growth[0], growth[2]]}), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "all", set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None)
