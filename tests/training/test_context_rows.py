"""the training row sources: span filters (durations, date labels), date/time frames, weak-entity contexts, name contexts.
All word lists and patterns live in train/dataset/*.yaml; these tests check the behaviour on real examples from Nemotron.
Run: .venv/bin/python -m pytest tests/training/test_context_rows.py -q"""
import random
import re
import sys
from pathlib import Path

import pytest
from faker import Faker

ROOT = Path(__file__).resolve().parents[2]
from dataset_core import to_gliner  # noqa: E402
import context_rows  # noqa: E402

DUR = ROOT / "train/dataset/data/duration_patterns.yaml"
DATE_LABELS = ROOT / "train/dataset/data/date_label_patterns.yaml"
DT = ROOT / "train/dataset/data/date_time_frames.yaml"
WEAK = ROOT / "train/dataset/data/weak_entity_contexts.yaml"
NAMES = ROOT / "train/dataset/data/name_contexts.yaml"

# real `time` spans of the Nemotron-PII train split (US), measured
DURATIONS = ["30 minutes", "2 hours", "10 hours per week", "Within 24 hours of request", "two hours", "six months", "1st day", "thirty (30) days",
             "net 30 days", "7 days a week", "1-3 business days", "2 hours 15 minutes", "0.234 seconds", "every day", "-8 hours", "Every 4 hours",
             "During Business Hours", "end of the day", "48 hours", "1 hour", "a 45-minute", "for 3 days", "every six months", "three business days",
             "72 beats per minute", "daylight hours", "1st of each month", "first day of each month", "Time of Day", "Preferred Time of Day for Appointments"]
CLOCKS = ["19:23", "12:00 PM", "10h30", "10:15 AM EST", "09:00 - 21:00", "14:30:00Z", "quarter past ten", "five to eleven", "10:30am", "7:23 PM",
          "2:00 PM", "3pm", "00:01:35.00", "14:23:30+01:00", "08:45 UTC", "15:00 - 16:30", "6:00 AM"]


def test_duration_filter_drops_durations_keeps_clock_times():
    f = context_rows.SpanFilters.load([{"labels": ["time_of_day", "nv:time"], "file": DUR}])
    for t in DURATIONS:
        assert f.drops("nv:time", t) and f.drops("time_of_day", t), t
    for t in CLOCKS:
        assert not f.drops("nv:time", t), t


def test_filter_only_touches_its_labels():
    f = context_rows.SpanFilters.load([{"labels": ["time_of_day"], "file": DUR}])
    assert not f.drops("first_name", "2 hours") and not f.drops("date_general", "2 hours")


def test_date_label_filter_drops_form_labels_blanks_and_bare_years_keeps_real_dates():
    f = context_rows.SpanFilters.load([{"labels": ["date_general", "nv:date"], "file": DATE_LABELS}])
    for t in ["Expiration Date", "Start Date", "______________", "[Date]", "MM/DD/YYYY", "To be determined", "Date of Issue", "Dates of Employment", "2024", "1985"]:
        assert f.drops("nv:date", t), t
    for t in ["March 5, 2024", "03/05/2024", "2024-03-05", "June", "first day of January", "5 Mar", "March 2024", "3rd of March", "June 2019"]:
        assert not f.drops("date_general", t), t


def test_filter_rejects_bad_files(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("drop_if: ['(unclosed']\n")
    with pytest.raises(context_rows.FramesError):
        context_rows.SpanFilters.load([{"labels": ["a"], "file": p}])
    with pytest.raises(context_rows.FramesError):
        context_rows.SpanFilters.load([{"labels": ["a"], "file": tmp_path / "missing.yaml"}])


def test_expand_tokens_and_unknown_token_is_loud():
    rng = random.Random(1)
    assert re.fullmatch(r"v\d\.\d{2}", context_rows.expand("v{i:1-9}.{i:10-99}", rng, {}))
    assert context_rows.expand("{pick:a}", rng, {"a": ["x"]}) == "x"
    with pytest.raises(context_rows.FramesError):
        context_rows.expand("{nope}", rng, {})


# ---- date / time frames ----
CLOCK_RE = re.compile(r"\d{1,2}(:\d{2}|h\d{2}|\s?([ap]\.?m\.?))", re.I)
DATE_RE = re.compile(r"\d|(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec|"
                     r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre|Januar|März|Juni|Juli|Oktober|Dezember|enero|marzo|mayo|junio)", re.I)


@pytest.fixture(scope="module")
def dt_spec():
    return context_rows.load_date_time(DT)


@pytest.mark.parametrize("label", ["date_general", "time_of_day", "date_time_stamp"])
def test_positive_rows_tag_exactly_the_value_in_every_frame(dt_spec, label):
    rng = random.Random(7)
    seen_frames = set()
    for _ in range(1500):
        frame = rng.choice(dt_spec["frames"][label])
        text, spans = context_rows.dt_positive(dt_spec, label, frame, rng)
        seen_frames.add(frame)
        assert len(spans) == 1 and spans[0][2] == label
        s, e, _ = spans[0]
        v = text[s:e]
        assert v == v.strip() and v and "{" not in text
        to_gliner(text, spans)
        if label == "time_of_day":
            assert CLOCK_RE.search(v), v
            assert not context_rows.SpanFilters.load([{"labels": [label], "file": DUR}]).drops(label, v), v
        elif label == "date_general":
            assert DATE_RE.search(v) and not re.fullmatch(r"\d{4}", v), v
        else:
            assert CLOCK_RE.search(v) and DATE_RE.search(v), v
    assert len(seen_frames) == len(dt_spec["frames"][label])


def test_formats_cover_the_required_styles(dt_spec):
    rng = random.Random(3)
    vals = []
    for _ in range(3000):
        for label in ("date_general", "time_of_day", "date_time_stamp"):
            t, sp = context_rows.dt_positive(dt_spec, label, rng.choice(dt_spec["frames"][label]), rng)
            vals.append(t[sp[0][0]:sp[0][1]])
    joined = "\n".join(vals)
    for name, rx in {"iso": r"\b\d{4}-\d{2}-\d{2}\b", "us": r"\b\d{2}/\d{2}/\d{4}\b", "eu_dot": r"\b\d{2}\.\d{2}\.\d{4}\b", "written": r"\b[A-Z][a-z]+ \d{1,2}, \d{4}\b",
                     "abbr": r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2}\b", "ordinal": r"\b\d{1,2}(st|nd|rd|th) of [A-Z][a-z]+\b",
                     "weekday": r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,? ", "month_year": r"^[A-Z][a-z]+ \d{4}$", "h12": r"\b\d{1,2}:\d{2} [AP]M\b", "pm_short": r"\b\d{1,2}(am|pm)\b",
                     "h24": r"\b(1[3-9]|2[0-3]):\d{2}\b", "seconds": r"\b\d{2}:\d{2}:\d{2}\b", "tz": r"\b\d{2}:\d{2} (UTC|EST|PST|GMT|CET)\b", "iso_ts": r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"}.items():
        assert re.search(rx, joined, re.M), name


def test_negatives_are_untagged_and_cover_years_versions_ranges_parts_durations_ratios(dt_spec):
    rng = random.Random(5)
    texts = [context_rows.dt_negative(dt_spec, rng.choice(dt_spec["negative_frames"]), rng) for _ in range(2500)]
    assert all("{" not in t and t == t.strip() for t in texts)
    joined = "\n".join(texts)
    for name, rx in {"year_label": r"\b(19|20)\d{2} (Market|Annual|Budget)", "version": r"\bv?\d+\.\d+\.\d+\b", "pages": r"\bpages? \d+-\d+", "part": r"\b(PN|Part)\W*[A-Z0-9-]{5,}",
                     "duration": r"\b\d+ (hours|minutes|days)\b|\d+-minute", "ratio": r"\b\d+:\d+ (ratio|win|odds)|ratio of \d+:\d+|aspect ratio"}.items():
        assert re.search(rx, joined), name
    # a negative must never contain a real calendar date or a clock time: that would be an untagged PII value
    for t in texts:
        assert not re.search(r"\b\d{1,2}:\d{2}\s?([AP]M)\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b", t, re.I), t


def test_frames_are_checked_at_load(tmp_path):
    bad = tmp_path / "f.yaml"
    bad.write_text("years: {min: 2000, max: 2001}\nlang: {}\nformats: {date_general: ['{Y}']}\nframes: {date_general: ['no placeholder']}\nnegative_frames: ['x']\n")
    with pytest.raises(context_rows.FramesError):
        context_rows.load_date_time(bad)


# ---- weak entities ----
def test_weak_negatives_are_untagged_generic_role_words_not_a_person_title():
    spec = context_rows.load_weak(WEAK)
    rng = random.Random(2)
    texts = [context_rows.expand(rng.choice(spec["negatives"]), rng, spec["lists"]) for _ in range(1500)]
    joined = "\n".join(texts)
    for needle in ["Service Team", "Dear Sir", "Occupation:", "Employment status", "unique"]:
        assert needle in joined, needle
    assert all("{" not in t for t in texts)


def test_database_connection_string_context_frames_have_one_value_slot():
    spec = context_rows.load_weak(WEAK)
    frames = spec["positive_frames"]["database_connection_string"]
    assert len(frames) >= 8 and all(f.count("{value}") == 1 for f in frames)


# ---- name contexts ----
@pytest.fixture(scope="module")
def name_spec():
    return context_rows.load_names(NAMES)


def _name_rows(name_spec, n=1500, seed=11):
    rng, fake = random.Random(seed), Faker("en_US")
    fake.seed_instance(seed)
    return [context_rows.name_context_row(name_spec, rng.choice(name_spec["frames"]), rng, fake) for _ in range(n)]


def test_name_rows_align_use_only_first_last_and_keep_titles_outside(name_spec):
    titles = tuple(name_spec["titles"])
    for text, spans in _name_rows(name_spec):
        assert spans and {l for _, _, l in spans} <= {"first_name", "last_name"}
        to_gliner(text, spans)
        for s, e, _ in spans:
            v = text[s:e]
            assert v == v.strip() and "," not in v and not v.rstrip(".") in {t.rstrip(".") for t in titles}, (text, v)
            assert not any(v.startswith(t + " ") for t in titles), (text, v)


def test_name_rows_cover_court_legal_form_table_lone_surname_initial(name_spec):
    rows = _name_rows(name_spec, 3000)
    joined = "\n".join(t for t, _ in rows)
    for name, rx in {"court_title": r"\b(Mr|Mrs|Ms|Dr)\.? [A-Z][a-z]+ (appeared|for the|gave)", "v_case": r" v [A-Z]", "table": r"\|", "form": r"(Surname|Last name):", "initial": r"\b[A-Z]\. [A-Z][a-z]+"}.items():
        assert re.search(rx, joined), name
    lone = [t for t, sp in rows if len(sp) == 1 and sp[0][2] == "last_name"]
    assert len(lone) > 100
    assert any(l == "first_name" and t[s:e].endswith(".") for t, sp in rows for s, e, l in sp)      # an initial is the first_name span


def test_name_rows_are_deterministic(name_spec):
    assert _name_rows(name_spec, 50) == _name_rows(name_spec, 50)
