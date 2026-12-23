"""privy (beki/privy, MIT) rows -> our labels. A row is kept only when EVERY tagged value in it maps to one of our entities (or is
explicitly allowed untagged); otherwise real PII would be left untagged and taught as 'not PII'."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train" / "dataset"))
from external_sources import load_privy  # noqa: E402

MAP = {"US_PASSPORT": "passport_number", "PERSON": "person_name"}
OK = ["O"]


def rec(text, *spans, tid="t1"):
    return {"full_text": text, "template_id": tid,
            "spans": [{"entity_type": t, "entity_value": text[s:e], "start_position": s, "end_position": e} for t, s, e in spans]}


def run(tmp_path, rows, **kw):
    p = tmp_path / "d.json"
    p.write_text(json.dumps(rows))
    return list(load_privy(p, MAP, OK, min_chars=10, max_chars=500, **kw))


def test_a_fully_mapped_row_is_kept_with_our_ids(tmp_path):
    t = "Passport A1234567 belongs to Jane Roe."
    out = run(tmp_path, [rec(t, ("US_PASSPORT", 9, 17), ("PERSON", 29, 37))])
    assert len(out) == 1 and [(t[s:e], i) for s, e, i in out[0][2]] == [("A1234567", "passport_number"), ("Jane Roe", "person_name")]


def test_a_row_with_an_unmapped_pii_type_is_dropped(tmp_path):
    t = "Passport A1234567 lives in Paris."
    assert run(tmp_path, [rec(t, ("US_PASSPORT", 9, 17), ("LOCATION", 27, 32))]) == []


def test_untagged_O_spans_are_allowed_and_not_labelled(tmp_path):
    t = "Passport A1234567 and code ZZ-99."
    out = run(tmp_path, [rec(t, ("US_PASSPORT", 9, 17), ("O", 27, 32))])
    assert len(out) == 1 and len(out[0][2]) == 1


def test_misaligned_spans_bytes_artifacts_and_wrong_lengths_are_dropped(tmp_path):
    bad = rec("Passport A1234567 ok.", ("US_PASSPORT", 9, 17)); bad["spans"][0]["entity_value"] = "WRONG"
    junk = rec("b'Passport A1234567 ok.'", ("US_PASSPORT", 11, 19))
    short = rec("A1234567", ("US_PASSPORT", 0, 8))
    assert run(tmp_path, [bad, junk, short]) == []


def test_per_label_cap_limits_how_many_rows_one_label_can_fill(tmp_path):
    rows = [rec(f"Passport A12345{n:02d} ok here.", ("US_PASSPORT", 9, 17), tid=f"t{n}") for n in range(10)]
    assert len(run(tmp_path, rows, per_label_cap=4)) == 4
