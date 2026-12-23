"""Generated dates must be relative to a fixed reference date, not to the day the build runs:
otherwise the same seed gives different data on different days and a dataset cannot be reproduced."""
import importlib.util
from datetime import date
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("gen_data_under_test", Path(__file__).resolve().parents[2] / "train" / "dataset" / "entity_templates.py")
gd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gd)


@pytest.fixture
def spy(monkeypatch):
    calls = []

    def fake_between(date_start, date_end):
        calls.append((date_start, date_end))
        return date_end
    monkeypatch.setattr(gd.fake, "date_between_dates", fake_between)
    monkeypatch.setattr(gd, "REFERENCE_DATE", date(2020, 1, 1), raising=False)
    return calls


def test_date_of_birth_range_is_relative_to_the_reference_date(spy):
    gd._date_mmddyyyy()
    assert spy == [(date(1929, 1, 1), date(2019, 1, 1))]        # 91 to 1 years before 2020-01-01


def test_clinical_date_range_is_relative_to_the_reference_date(spy):
    gd._date_clinical()
    assert spy == [(date(2015, 1, 1), date(2020, 1, 1))]        # last 5 years up to the reference date


def test_leap_day_reference_does_not_crash(monkeypatch):
    monkeypatch.setattr(gd, "REFERENCE_DATE", date(2024, 2, 29), raising=False)
    assert gd._date_clinical() and gd._date_mmddyyyy()
