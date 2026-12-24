"""Linear-time-by-construction lint for the regexes the service runs.

A pattern whose every repeat is bounded costs at most (text length x a constant) per start position, so it cannot freeze the service
on a long run of one character; nothing is ever timed out or skipped at request time. The lint uses Python's own regex parser, so
"bounded" is measured on the parsed pattern, not guessed from the text.

Nested repeats are the dangerous case: an outer repeat of N over an inner repeat of M gives up to N x M ways to split the same text, and
a chain of three multiplies again. The lint therefore measures the PRODUCT of the repeat counts along every nesting chain and refuses a
pattern above `global.pattern_nested_product_max`, unless the pattern is in the generated review record data/pattern_review.json (written by
scripts/review_patterns.py only for patterns that pass the stdlib-`re` timing gate of tests/unit/test_pattern_linear_time.py; nobody edits it by hand).

It walks EVERY parser node kind (atomic groups, possessive repeats, conditionals, lookarounds, branches). A node kind it does not know
is REFUSED (fail closed), so a new Python version cannot let an unreviewed construct through.

`re._parser` is private API. The lint was written against the versions in SUPPORTED_PYTHON; tests/unit/test_pattern_lints.py fails
loudly on any other version so a person re-checks the node shapes below before the upgrade ships."""
from __future__ import annotations

import hashlib
import re
import sys
from re import _constants as _c
from re import _parser as _p

SUPPORTED_PYTHON = ((3, 11), (3, 12), (3, 13))      # node shapes below verified on these (3.12 in production)
_REPEATS = (_c.MAX_REPEAT, _c.MIN_REPEAT, _c.POSSESSIVE_REPEAT)
# node kinds that hold no sub-pattern, and so cannot repeat anything
_LEAVES = (_c.LITERAL, _c.NOT_LITERAL, _c.IN, _c.ANY, _c.AT, _c.CATEGORY, _c.RANGE, _c.NEGATE, _c.GROUPREF)


class Issue(str):
    """A lint message that also carries a stable `code` (callers branch on it, never on the wording)."""
    code: str

    def __new__(cls, code: str, message: str):
        obj = super().__new__(cls, message)
        obj.code = code
        return obj


def _children(op, av):
    """Sub-patterns of a node, or None when the node kind is not known."""
    if op in _LEAVES:
        return []
    if op in _REPEATS:
        return [av[2]]
    if op == _c.SUBPATTERN:
        return [av[-1]]
    if op == _c.BRANCH:
        return list(av[1])
    if op in (_c.ASSERT, _c.ASSERT_NOT):
        return [av[1]]
    if op == _c.ATOMIC_GROUP:
        return [av]
    if op == _c.GROUPREF_EXISTS:
        return [b for b in av[1:] if b is not None]
    return None


def _scan(items, mult: int, depth: int, unknown: list[str]) -> int:
    """Largest product of repeat counts along a chain of >= 2 nested repeats (0 when none); unknown node kinds are collected."""
    worst = 0
    for op, av in getattr(items, "data", items):
        kids = _children(op, av)
        if kids is None:
            unknown.append(str(op))
            continue
        m, d = mult, depth
        if op in _REPEATS and av[1] > 1:
            m, d = mult * av[1], depth + 1
            if d >= 2:
                worst = max(worst, m)
        for kid in kids:
            worst = max(worst, _scan(kid, m, d, unknown))
    return worst


def lint_regex(regex: str, max_width: int, nested_product_max: int) -> list[Issue]:
    """Problems of one pattern (empty list = fine). Flags: IGNORECASE|MULTILINE as in production (width does not depend on case)."""
    tree = _p.parse(regex, re.IGNORECASE | re.MULTILINE)
    _lo, hi = tree.getwidth()
    issues: list[Issue] = []
    if hi >= _c.MAXREPEAT:
        issues.append(Issue("unbounded", "has an unbounded repeat (+, *, {n,}): write a bound such as {1,64}"))
    elif hi > max_width:
        issues.append(Issue("too_wide", f"maximum match width {hi} is above global.pattern_max_width {max_width}"))
    unknown: list[str] = []
    product = _scan(tree, 1, 0, unknown)
    if unknown:
        issues.append(Issue("unsupported_node", f"contains regex node kind(s) the lint does not understand: {sorted(set(unknown))}; refused (fail closed)"))
    if product > nested_product_max:
        issues.append(Issue("nested", f"nested repeats multiply to {product} possible splits (limit global.pattern_nested_product_max {nested_product_max}); "
                                      f"split the parts by a separator the inner class cannot match, or run scripts/review_patterns.py so the timing gate records it"))
    return issues


# ---- strict ambiguity rule: for patterns nobody has timed (client patterns from POST /api/entities, new yaml patterns) ----
# A count product cannot prove linear time: `(?:a|aa){1,1000}c` and `\\w{1,16384}\\w{1,16384}x` are exponential/quadratic with tiny counts. The cause is
# AMBIGUITY (one text matched in more than one way), so the strict rule refuses its three shapes outright: a variable repeat, optional item or
# alternation inside a repeat, and two variable repeats side by side (optional items between them allowed to be skipped) whose characters overlap.
_UNIVERSE = frozenset(range(0x500))
_CAT = {_c.CATEGORY_DIGIT: r"\d", _c.CATEGORY_NOT_DIGIT: r"\D", _c.CATEGORY_SPACE: r"\s", _c.CATEGORY_NOT_SPACE: r"\S",
        _c.CATEGORY_WORD: r"\w", _c.CATEGORY_NOT_WORD: r"\W"}
_CAT_SETS: dict = {}


def _category(cat) -> frozenset:
    if cat not in _CAT_SETS:
        rx = re.compile(_CAT[cat]) if cat in _CAT else None
        _CAT_SETS[cat] = _UNIVERSE if rx is None else frozenset(c for c in _UNIVERSE if rx.match(chr(c)))
    return _CAT_SETS[cat]


def _fold(chars: frozenset) -> frozenset:
    return chars | {ord(f(chr(c))) for c in chars if c < 0x80 for f in (str.lower, str.upper)}


def _chars(items) -> frozenset:
    """Every character the sub-pattern can consume (a superset; unknown kinds count as everything)."""
    out: set = set()
    for op, av in getattr(items, "data", items):
        if op == _c.LITERAL:
            out.add(av)
        elif op == _c.NOT_LITERAL:
            out |= _UNIVERSE - {av}
        elif op == _c.ANY:
            out |= _UNIVERSE
        elif op == _c.CATEGORY:
            out |= _category(av)
        elif op == _c.IN:
            neg, cur = False, set()
            for o, a in av:
                if o == _c.NEGATE:
                    neg = True
                elif o == _c.LITERAL:
                    cur.add(a)
                elif o == _c.RANGE:
                    cur |= set(range(a[0], min(a[1], 0x4ff) + 1))
                elif o == _c.CATEGORY:
                    cur |= _category(a)
            out |= (_UNIVERSE - cur) if neg else cur
        elif op in (_c.AT, _c.ASSERT, _c.ASSERT_NOT):
            continue
        else:
            kids = _children(op, av)
            if kids is None or op == _c.GROUPREF:
                out |= _UNIVERSE
            for k in kids or []:
                out |= _chars(k)
    return _fold(frozenset(out))


def _width(items) -> tuple[int, int]:
    return _p.SubPattern(_p.State(), list(getattr(items, "data", items))).getwidth()


def _ambiguity(items, in_repeat: bool, found: list[str]) -> None:
    pending: list[frozenset] = []
    for op, av in getattr(items, "data", items):
        kids = _children(op, av)
        if kids is None:
            continue                                    # reported as unsupported_node by lint_regex
        if op in (_c.GROUPREF, _c.GROUPREF_EXISTS):
            found.append("a back-reference or conditional (cannot be proven linear)")
            continue
        lo, hi = _width([(op, av)])
        variable = lo != hi
        if in_repeat and (variable or op == _c.BRANCH):      # equal-width branches (a|a) are ambiguous too
            found.append("a variable repeat, optional item or alternation inside a repeat (ambiguous: one text can match in many ways)")
        child_in_repeat = in_repeat or (op in _REPEATS and av[1] > 1)
        for kid in kids:
            _ambiguity(kid, child_in_repeat, found)
        if variable:
            cs = _chars([(op, av)])
            if any(cs & prev for prev in pending):
                found.append("two adjacent variable repeats whose characters overlap (ambiguous split point)")
            pending = [cs] if lo > 0 else pending + [cs]
        elif lo > 0:
            pending = []


def lint_strict(regex: str) -> list[Issue]:
    """Ambiguity findings for a pattern that has not been timed (empty = none). Fail closed."""
    found: list[str] = []
    try:
        _ambiguity(_p.parse(regex, re.IGNORECASE | re.MULTILINE), False, found)
    except IndexError:                                   # a group reference inside a sub-pattern: width unknown, so refuse
        found.append("a back-reference or conditional (cannot be proven linear)")
    return [Issue("ambiguous", m) for m in dict.fromkeys(found)]


def pattern_digest(regex: str, case: str) -> str:
    """Identity of a pattern for the generated review record (data/pattern_review.json): its text and effective case mode. Not its position, so adding or
    reordering patterns never moves an exemption onto a different pattern; any edit of the text makes the pattern unreviewed again."""
    return hashlib.sha256(f"{case}\n{regex}".encode("utf-8")).hexdigest()


def value_max_width(regex: str) -> int:
    """Longest text group 1 (or, without a group, the whole match) can capture, from the parsed pattern; MAXREPEAT-sized when unbounded."""
    tree = _p.parse(regex, re.IGNORECASE | re.MULTILINE)

    def find(items):
        for op, av in getattr(items, "data", items):
            if op == _c.SUBPATTERN and av[0] == 1:
                return av[-1]
            for kid in _children(op, av) or []:
                got = find(kid)
                if got is not None:
                    return got
        return None
    return (find(tree) or tree).getwidth()[1]


def python_is_supported() -> bool:
    return sys.version_info[:2] in SUPPORTED_PYTHON
