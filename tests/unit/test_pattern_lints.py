"""Lints over every yaml pattern. They run on the yaml text, so a new pattern that breaks a rule fails CI before release."""
import re
from pathlib import Path

import yaml

from config import DEFAULT_ENTITIES_CONFIG

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_CLASS = re.compile(r"\[(?:\\.|[^\]])*\]")
_CASE_GUARD = re.compile(r"\(\?-i:(?:[^()]|\([^()]*\))*\)")      # (?-i:...) groups are already case sensitive
_CODE_LIST = re.compile(r"\((?:\?:)?(?:[A-Z]{2}\|){5,}")          # (AL|AK|AZ|...) : a list of upper-case codes


def _patterns():
    """[(id "entity#index", regex, case)] for the one entities yaml (all profiles)."""
    out = []
    for path in (DEFAULT_ENTITIES_CONFIG,):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        default = (doc.get("global") or {}).get("pattern_case", "insensitive")
        for e in doc["entities"]:
            for i, p in enumerate(e.get("patterns", [])):
                rx, case = (p, None) if isinstance(p, str) else (p["regex"], p.get("case"))
                out.append((f"{e['id']}#{i}", rx, case or default))
    return out


def relies_on_case(regex: str) -> bool:
    """True when the pattern has an upper-case-only class or a list of upper-case codes outside a (?-i:...) group."""
    q = _CASE_GUARD.sub("", regex)
    upper = [c for c in _CLASS.findall(q) if "A-Z" in c and "a-z" not in c and not c.startswith("[^")]
    return bool(upper or _CODE_LIST.search(q))


def _allow_entry_is_honest(entry) -> bool:
    """An allow-list entry is either `status: unreviewed-debt` (nobody decided it) or carries its own verified `reason`."""
    return entry.get("status") == "unreviewed-debt" or bool(entry.get("reason"))


def _report_debt(name: str, allow: dict) -> int:
    debt = sum(1 for v in allow.values() if v.get("status") == "unreviewed-debt")
    print(f"\n{name}: {debt} unreviewed-debt, {len(allow) - debt} with a verified reason")
    return debt


def _group1(rx: str):
    """Text of the first capturing group (the value class) of a pattern."""
    i, cls, stack = 0, False, []
    while i < len(rx):
        c = rx[i]
        if c == "\\":
            i += 2
            continue
        if cls:
            cls, i = c != "]", i + 1
            continue
        if c == "[":
            cls, i = True, i + 1
            continue
        if c == "(":
            stack.append((i, rx[i + 1] != "?" or (rx[i + 1:i + 3] == "?P" and rx[i + 3] == "<")))
        elif c == ")":
            s, cap = stack.pop()
            if cap:
                return rx[s + 1:i] if not rx[s + 1:].startswith("?P<") else rx[rx.index(">", s) + 1:i]
        i += 1
    return None


def test_upper_case_classes_need_case_sensitive_or_allow_list():
    """A pattern that only makes sense in upper case must say `case: sensitive`, or be listed (with a reason) in
    tests/fixtures/case_lint_allow.yaml. The list is known debt: a flip must first be replayed on validation_v5 (flipping all
    109 at once made 31 real values visible: username#8 camelCase handles, social handles)."""
    allow = yaml.safe_load((FIXTURES / "case_lint_allow.yaml").read_text(encoding="utf-8"))
    assert all(_allow_entry_is_honest(v) for v in allow.values()), "every entry needs its own reason or `status: unreviewed-debt`"
    _report_debt("case_lint_allow", allow)
    flagged = {pid for pid, rx, case in _patterns() if case == "insensitive" and relies_on_case(rx)}
    assert sorted(flagged - set(allow)) == [], "new case-reliant insensitive patterns: add `case: sensitive` or an allow-list entry"
    assert sorted(set(allow) - flagged) == [], "stale allow-list entries (fixed or removed patterns): delete them"


def test_lint_detects_a_case_reliant_pattern():
    assert relies_on_case(r"\b(AL|AK|AZ|AR|CA|CO)\b") is True
    assert relies_on_case(r"[A-Z]{2}\d{4}") is True
    assert relies_on_case(r"[A-Za-z]{2}\d{4}") is False
    assert relies_on_case(r"(?-i:[A-Z]{2})\d{4}") is False


# ---- keyword alternatives end on a word edge (RC3) ------------------------------------------------------------------
from re import _constants as _C  # noqa: E402
from re import _parser as _P  # noqa: E402


def _first_accepts_letter(items) -> bool:
    for op, av in getattr(items, "data", items):
        if op == _C.SUBPATTERN:
            return _first_accepts_letter(av[-1])
        if op in (_C.MAX_REPEAT, _C.MIN_REPEAT):
            return _first_accepts_letter(av[2])
        if op == _C.LITERAL:
            return chr(av).isalpha()
        if op == _C.NOT_LITERAL:
            return True
        if op == _C.IN:
            return any((o == _C.LITERAL and chr(a).isalpha()) or (o == _C.RANGE and any(chr(c).isalpha() for c in range(a[0], a[1] + 1)))
                       or (o == _C.CATEGORY and a == _C.CATEGORY_WORD) for o, a in av)
        if op == _C.BRANCH:
            return any(_first_accepts_letter(b) for b in av[1])
        return False
    return False


def _ends_with_letter(item) -> bool:
    op, av = item
    if op == _C.LITERAL:
        return chr(av).isalpha()
    if op == _C.SUBPATTERN:
        return bool(av[-1]) and _ends_with_letter(list(av[-1])[-1])
    if op == _C.BRANCH:
        return any(b and _ends_with_letter(list(b)[-1]) for b in av[1])
    if op in (_C.MAX_REPEAT, _C.MIN_REPEAT):
        return av[0] >= 1 and bool(av[2]) and _ends_with_letter(list(av[2])[-1])
    return False


def keyword_runs_into_value(regex: str) -> bool:
    """True when a keyword ending in a letter can be followed by a value that starts with a letter with NO word edge in between
    ('Device ID' + 'entifier' inside 'Device Identifier'): the gap between keyword and the first capture group can match nothing."""
    t = list(_P.parse(regex, re.IGNORECASE | re.MULTILINE))
    k = next((n for n, (op, av) in enumerate(t) if op == _C.SUBPATTERN and av[0] is not None), None)
    if not k:
        return False
    pre = t[:k]
    while pre and pre[-1][0] in (_C.MAX_REPEAT, _C.MIN_REPEAT) and pre[-1][1][0] == 0 and pre[-1][1][2][0][0] in (_C.IN, _C.LITERAL):
        pre.pop()
    return bool(pre) and _ends_with_letter(pre[-1]) and _first_accepts_letter(t[k][1][-1])


def test_keyword_alternatives_end_on_a_word_boundary():
    """A keyword + free value pattern needs a word edge (or a required separator) after the keyword. The patterns this was found in
    are fixed (device_identifier#3, employment_history#2, physical_characteristics#1); the rest is known debt in
    tests/fixtures/keyword_edge_allow.yaml: each needs its own replay on validation_v5 before the edge is added."""
    allow = yaml.safe_load((FIXTURES / "keyword_edge_allow.yaml").read_text(encoding="utf-8"))
    assert all(_allow_entry_is_honest(v) for v in allow.values()), "every entry needs its own reason or `status: unreviewed-debt`"
    _report_debt("keyword_edge_allow", allow)
    flagged = {pid for pid, rx, _case in _patterns() if keyword_runs_into_value(rx)}
    assert sorted(flagged - set(allow)) == [], "keyword runs into its value: add \\b (or a required separator), or an allow-list entry with a reason"
    assert sorted(set(allow) - flagged) == [], "stale allow-list entries: delete them"


def test_keyword_lint_sees_the_old_device_identifier_bug():
    assert keyword_runs_into_value(r"(?:Device\s{1,256}(?:ID|identifier))\s{0,256}[:#]?\s{0,256}([A-Za-z0-9\-]{4,20})") is True
    assert keyword_runs_into_value(r"(?:Device\s{1,256}(?:ID\b|identifier\b))\s{0,256}[:#]?\s{0,256}([A-Za-z0-9\-]{4,20})") is False


# ---- linear time by construction ---------------------------------------------------------------------------
import pytest  # noqa: E402

from config import AppConfig, Config  # noqa: E402
from exceptions import ConfigValidationError  # noqa: E402
from utils.pattern_lint import lint_regex  # noqa: E402


def test_lint_refuses_an_unbounded_repeat_and_accepts_a_bounded_one():
    assert any("unbounded" in m for m in lint_regex(r"\d+", 1000, 1024))
    assert any("unbounded" in m for m in lint_regex(r"(?:a|b)*c", 1000, 1024))
    assert lint_regex(r"\d{1,64}", 1000, 1024) == []


def test_lint_refuses_a_too_wide_pattern_and_a_nested_repeat():
    assert any("above global.pattern_max_width" in m for m in lint_regex(r"\w{1,500}\w{1,500}", 100, 1024))
    assert any("nested repeats multiply" in m for m in lint_regex(r"(?:\w{1,6}-){1,64}", 100_000, 100))
    assert lint_regex(r"(?:\w{1,6}-){1,4}", 100_000, 100) == []


def _yaml_with(tmp_path, pattern: str):
    path = tmp_path / "entities.yaml"
    path.write_text(f"entities:\n- id: e1\n  display_name: E1\n  patterns:\n  - '{pattern}'\n  masking: {{strategy: redact, format: '[E {{n}}]'}}\n", encoding="utf-8")
    return path


def test_startup_refuses_an_unbounded_pattern(tmp_path):
    with pytest.raises(ConfigValidationError, match=r"e1#0: has an unbounded repeat"):
        AppConfig(settings=Config(entities_config_path=_yaml_with(tmp_path, r"\d+")))


def test_startup_refuses_a_nested_pattern_that_is_not_in_the_review_record(tmp_path):
    nested = r"(?:\w{1,60}-){1,64}"
    with pytest.raises(ConfigValidationError, match="nested repeats multiply"):
        AppConfig(settings=Config(entities_config_path=_yaml_with(tmp_path, nested), pattern_review_path=tmp_path / "none.json"))


def test_startup_accepts_a_pattern_whose_digest_is_in_the_review_record(tmp_path):
    """the record is keyed by the digest of the pattern text + case mode, not by a position, and is written by scripts/review_patterns.py."""
    import json
    from utils.pattern_lint import pattern_digest
    nested = r"(?:\w{1,60}-){1,64}"
    record = tmp_path / "review.json"
    record.write_text(json.dumps({"digests": {pattern_digest(nested, "insensitive"): "e1#0"}}), encoding="utf-8")
    assert AppConfig(settings=Config(entities_config_path=_yaml_with(tmp_path, nested), pattern_review_path=record)).entities
    other = r"(?:\w{1,60}-){1,63}"                                           # an edited pattern is unreviewed again
    with pytest.raises(ConfigValidationError, match="nested repeats multiply"):
        AppConfig(settings=Config(entities_config_path=_yaml_with(tmp_path, other), pattern_review_path=record))


def test_an_unreadable_review_record_stops_the_start(tmp_path):
    bad = tmp_path / "review.json"; bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="review_patterns.py"):
        AppConfig(settings=Config(entities_config_path=_yaml_with(tmp_path, r"\d{1,4}"), pattern_review_path=bad))


def test_the_shipped_review_record_has_no_stale_digest():
    """A digest whose pattern was edited or removed means someone changed a pattern without running scripts/review_patterns.py."""
    import json
    from config import DEFAULT_ENTITIES_CONFIG
    from utils.pattern_lint import pattern_digest
    doc = yaml.safe_load(DEFAULT_ENTITIES_CONFIG.read_text(encoding="utf-8"))
    default = doc["global"].get("pattern_case", "insensitive")
    live = {pattern_digest(rx, case) for _id, rx, case in _patterns()}
    rec = json.loads((Path(DEFAULT_ENTITIES_CONFIG).parent / "data" / "pattern_review.json").read_text(encoding="utf-8"))["digests"]
    assert set(rec) <= live, f"stale entries (run scripts/review_patterns.py): {sorted(rec[d] for d in set(rec) - live)[:10]}"


def test_every_shipped_pattern_is_linear_by_construction():
    cfg = AppConfig()                       # the startup lint runs on load; this is the CI form of the same check
    g = cfg.global_config
    bad = [(e.id, i, m) for e in cfg.entities for i, s in enumerate(e.patterns)
           for m in lint_regex(s.regex, g.pattern_max_width, g.pattern_nested_product_max)
           if m.code != "nested"]                  # nested products are judged by the timing gate and the review record
    assert bad == []


# ---- the lint walks every node kind and measures the product of nested repeat counts --------------------------
import sys  # noqa: E402

from utils import pattern_lint  # noqa: E402


@pytest.mark.parametrize("rx", [
    r"(?:a{1,256}){1,8}c",                    # 2,048 splits, >20 s on 200 chars of `a`; the old lint returned []
    r"(?>(?:a{1,64}){1,64})b",                # atomic group (was not walked)
    r"(?:(?:a{1,64}){1,64}+)b",               # possessive outer repeat
    r"(?:(a)|b)(?(1)(?:c{1,64}){1,64}|d)",    # conditional (was not walked)
    r"(?=(?:a{1,64}){1,64})a",                # lookahead
    r"(?<=(?:a{1,64}){1,64})a",               # lookbehind
    r"(?:x(?:y{1,32}){1,32}){1,32}z",         # three levels multiply: 32768
])
def test_lint_refuses_nested_repeats_hidden_in_any_node_kind(rx):
    assert any(m.code == "nested" for m in lint_regex(rx, 10**9, 1024)), rx


def test_lint_accepts_a_separated_nested_pattern_below_the_product_limit():
    assert lint_regex(r"(?:\d{1,3}\.){1,3}\d{1,3}", 10**9, 1024) == []


def test_lint_fails_closed_on_a_node_kind_it_does_not_know(monkeypatch):
    monkeypatch.setattr(pattern_lint, "_LEAVES", tuple(x for x in pattern_lint._LEAVES if x != pattern_lint._c.AT))
    issues = lint_regex(r"^a{1,4}$", 10**9, 1024)
    assert [m.code for m in issues] == ["unsupported_node"]


def test_the_lint_is_pinned_to_the_python_versions_it_was_checked_on():
    """re._parser is private: a Python upgrade must come with a re-check of the node shapes (utils/pattern_lint.py)."""
    assert pattern_lint.python_is_supported(), (
        f"Python {sys.version_info[:2]} is not in pattern_lint.SUPPORTED_PYTHON: re-check re._parser node shapes, run this file and the "
        "timing gate, then add the version")


def test_keyword_edge_reasons_that_claim_a_non_word_value_are_true():
    """The old copied reason 'needs digits or a prefix' was false for 67 of 110 entries. A `reason` is now only kept
    where group 1 really cannot be a plain English word; everything else is `unreviewed-debt`."""
    allow = yaml.safe_load((FIXTURES / "keyword_edge_allow.yaml").read_text(encoding="utf-8"))
    rx_by_id = {pid: rx for pid, rx, _c in _patterns()}
    words = ["coverage", "provider", "number", "entifier", "details", "information"]
    liars = []
    for pid, entry in allow.items():
        if "reason" in entry:
            g = _group1(rx_by_id[pid])
            if g is None or any(re.fullmatch(g, w, re.I) for w in words):
                liars.append(pid)
    assert liars == [], f"reason claims a non-word value but group 1 accepts a plain word: {liars}"
