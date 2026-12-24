"""When when the loose bare patterns are made to need context, bare values of other kinds that they covered "by accident" become readable
(test half: 27 CPF/IMEI-like ids, 21 case numbers ...). The proper rules are checksum rules: an 11-digit number is a CPF only if its two check digits are right, a
15-digit number is an IMEI only if it passes Luhn; a court number such as CV-20-451332 or "Application no. 59645/00" has a fixed form. Measured on validation_v5: 133 of 133 CPFs and
126 of 126 IMEIs pass their checksum; 0 of 233 bare 11-digit runs in the whole set is a valid CPF that is not a gold value. Patterns live in yaml; checks are validators."""
import pytest

from config import AppConfig, Config
from pathlib import Path
from pipeline.pattern_layer import PatternLayer
from pipeline.span_merger import SpanMerger
from pipeline.validators import VALIDATORS

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex only
    return PatternLayer(AppConfig(settings=Config(model_profile="nvidia")))        # one entities file; the 141-entity (nvidia) profile


def found(layer, text, eid):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == eid]


def kept(layer, text, eid):
    """After the merger: the checksum (fit_validator) drops a bare value that fails it."""
    spans = layer._run_custom_patterns(text)
    return [s.text for s in SpanMerger().merge_all(spans, layer._config.entities_by_id, text) if s.entity_id == eid]


@pytest.mark.parametrize("v,ok", [("529.982.247-25", True), ("52998224725", True), ("11144477735", True), ("52998224724", False), ("11111111111", False),
                                  ("5299822472", False), ("abc", False), ("", False)])
def test_cpf_checksum(v, ok):
    assert VALIDATORS["cpf"](v) is ok


@pytest.mark.parametrize("v,ok", [("490154203237518", True), ("49-015420-323751-8", True), ("49 015420 323751 8", True), ("490154203237519", False),
                                  ("49015420323751", False), ("", False)])
def test_imei_checksum(v, ok):
    assert VALIDATORS["imei"](v) is ok


def test_a_bare_valid_cpf_is_found_without_a_keyword(layer):
    assert "52998224725" in kept(layer, "Cliente 52998224725 aprovado", "national_id_cpf")


def test_a_bare_eleven_digit_number_with_bad_check_digits_is_not_a_cpf(layer):
    assert kept(layer, "Order 52998224724 shipped", "national_id_cpf") == []


@pytest.mark.parametrize("text,value", [("Device 49-015420-323751-8 registered", "49-015420-323751-8"), ("Device 490154203237518 registered", "490154203237518")])
def test_a_bare_valid_imei_with_or_without_separators_is_found(layer, text, value):
    assert value in kept(layer, text, "imei")


def test_a_bare_fifteen_digit_number_with_bad_luhn_is_not_an_imei(layer):
    assert kept(layer, "Ref 490154203237519 closed", "imei") == []


@pytest.mark.parametrize("text,value", [
    ("Civil matter CV-20-451332 was filed", "CV-20-451332"),
    ("The case originated in an application (no. 59645/00) against the Republic", "59645/00"),
    ("joined to other applications (nos. 60525/00, 60933/00, 60937/00 and 61038/00)", "60933/00"),
    ("joined to other applications (nos. 60525/00, 60933/00, 60937/00 and 61038/00)", "61038/00"),
])
def test_court_and_application_numbers_are_case_numbers(layer, text, value):
    assert value in found(layer, text, "case_number")


@pytest.mark.parametrize("text", ["Page 12345/67 of the report", "The ratio is 3/4 here", "Room 12-34 is open", "tax years covering 1996/97 and 1997/98", "no. 12 of the list"])
def test_unrelated_slashes_and_codes_are_not_case_numbers(layer, text):
    assert found(layer, text, "case_number") == []
