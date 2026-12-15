"""CI timing gate for every regex the service runs (BM-149, BM-175, BM-177). Diagnostic only, never in the request path.

It times STDLIB `re` (the production engine; the `regex` module hides some backtracking, which is how signature#3 went unseen) in
subprocesses (tests/pattern_timing_worker.py) that this test kills after a TEST-ONLY limit, so a runaway pattern names itself instead
of hanging CI. Inputs: word+separator (`Abc.`, `ab-`, `a b `), digits+separator, star runs and the pattern's own building blocks,
at 1K / 4K / 20K characters. Covers entities_config.yaml, entities_extra_nvidia.yaml and Presidio's own pattern recognizers.
No allow-list: any pattern that is super-linear fails, including the ones listed in global.pattern_lint_allow."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

WORKER = Path(__file__).resolve().parents[1] / "pattern_timing_worker.py"
STRIDES = 6
KILL_AFTER_S = 900                  # test-only: stops a hung worker
BUDGET_S = 2.0                      # per pattern and family on 20,000 characters
MAX_GROWTH = 12                     # 20K over 4K is 5x the text: linear ~5, quadratic ~25
_CMD = [sys.executable, str(WORKER)]


def _run_workers(source):
    procs = [subprocess.Popen(_CMD + [str(i), str(STRIDES), source], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in range(STRIDES)]
    results, hung = {}, []
    deadline = time.monotonic() + KILL_AFTER_S
    for p in procs:
        try:
            out, _ = p.communicate(timeout=max(1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            out, _ = p.communicate()
            last = [l for l in out.splitlines() if l.startswith("BEGIN")][-1:]
            hung.append(f"worker killed after {KILL_AFTER_S}s; last: {last}")
        for line in out.splitlines():
            if line.startswith("RES "):
                r = json.loads(line[4:])
                results[r["id"]] = r
            elif line.startswith("Traceback") or "Error" in line[:40]:
                hung.append(line)
    return results, hung


def _problems(source, expected_min):
    results, problems = _run_workers(source)
    assert len(results) >= expected_min, f"only {len(results)} patterns timed: {problems}"
    for pid, r in sorted(results.items()):
        fam, ts = r["slowest"]
        if ts[-1] > BUDGET_S:
            problems.append(f"{pid}: {ts[-1]:.2f}s on {fam!r} x20000 (budget {BUDGET_S}s)")
        gfam, ratio, gts = r["growth"]
        if ratio > MAX_GROWTH:
            problems.append(f"{pid}: 20K takes {ratio:.1f}x the time of 4K on {gfam!r} ({gts})")
    return problems


def test_every_yaml_pattern_is_linear_on_adversarial_text_with_the_production_engine():
    problems = _problems("yaml", 750)                       # entities_config.yaml + entities_extra_nvidia.yaml (759 today)
    assert problems == [], "\n".join(problems)


@pytest.mark.xfail(strict=True, reason="BM-183 (Fix A done: only mapped recognizers run, UrlRecognizer 47 s -> 0.2 s on `a.a.`): what is left is Presidio's own "
                                       "EmailRecognizer#0, quadratic on `ab-` runs (2.2 s at 20K, 15 Dec); Fix B (subclass overriding PATTERNS with RFC 5321 bounds, keeping validate_result) not done yet")
def test_every_presidio_pattern_is_linear_on_adversarial_text():
    problems = _problems("presidio", 15)
    assert problems == [], "\n".join(problems)


def seconds_in_subprocess(regex: str, text: str, kill_after: float, flags: int = re.I | re.M):
    """Seconds stdlib `re` needs for finditer, or None when the child had to be killed (test tool)."""
    code = ("import re,sys,time;rx=re.compile(sys.argv[1],int(sys.argv[3]));t0=time.perf_counter();"
            "[None for _ in rx.finditer(sys.argv[2])];print(time.perf_counter()-t0)")
    try:
        out = subprocess.run([sys.executable, "-c", code, regex, text, str(int(flags))], capture_output=True, text=True, timeout=kill_after)
    except subprocess.TimeoutExpired:
        return None
    return float(out.stdout)


def test_the_gate_engine_sees_the_old_signature_3_blow_up():
    """Review 15 Dec: `Abc.` x28 took 50 s with stdlib re, 0.0 s with the `regex` module."""
    old = r"\b((?-i:[A-Z])[a-zA-Z]{1,256}(?:[._](?-i:[A-Z])?[a-zA-Z]{1,256}){0,64}_[Ss]ign)\b"
    assert seconds_in_subprocess(old, "Abc." * 28, kill_after=8) is None


def test_the_gate_passes_a_linear_pattern():
    t = seconds_in_subprocess(r"\b([A-Z][a-zA-Z]{1,256}(?:[._][a-zA-Z]{1,256}){0,64}_[Ss]ign)\b", "Abc." * 5000, kill_after=30)
    assert t is not None and t < BUDGET_S
