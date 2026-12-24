"""the same flaw as the bank_name "My bank" bug. In 7 patterns the first word had to be Capitalised but the suffix word (college, hotel,
hospital, insurance, court ...) matched in ANY case, so "Our college", "The hotel", "Our hospital" were masked as names. A suffix inside a proper
name is written Capitalised or ALL CAPS."""
import pytest

from config import AppConfig
from pipeline.pattern_layer import PatternLayer


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex patterns only
    return PatternLayer(AppConfig())


def found(layer, text, entity_id):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == entity_id]


@pytest.mark.parametrize("text,entity", [
    ("Our college offers evening classes.", "university_name"),
    ("My school of thought is different.", "university_name"),
    ("The hotel was clean.", "hotel_name"),
    ("Our resort has a pool.", "hotel_name"),
    ("My hospital is closed today.", "hospital_name"),
    ("Our clinic opens at nine.", "hospital_name"),
    ("Her Health insurance covers it.", "insurance_company_name"),
    ("Our Family mutual is strong.", "insurance_company_name"),
    ("The Superior court ruled.", "court_name"),
    ("My Local district court said no.", "court_name"),
    ("My Local memorial is near.", "organization_name"),
])
def test_a_common_word_in_the_suffix_slot_is_not_a_name(layer, text, entity):
    assert found(layer, text, entity) == []


@pytest.mark.parametrize("text,value,entity", [
    ("Studied at Harvard University last year", "Harvard University", "university_name"),
    ("Studied at HARVARD UNIVERSITY last year", "HARVARD UNIVERSITY", "university_name"),
    ("Enrolled at Boston College.", "Boston College", "university_name"),
    ("Stayed at Grand Royal Hotel.", "Grand Royal Hotel", "hotel_name"),
    ("Booked the Sunset Resort.", "Sunset Resort", "hotel_name"),
    ("Treated at Sacred Heart Hospital.", "Sacred Heart Hospital", "hospital_name"),
    ("Treated at SACRED HEART HOSPITAL.", "SACRED HEART HOSPITAL", "hospital_name"),
    ("Seen at Westside Medical Center.", "Westside Medical Center", "hospital_name"),
    ("Insured by United Shield Insurance.", "United Shield Insurance", "insurance_company_name"),
    ("Insured by UNITED SHIELD INSURANCE.", "UNITED SHIELD INSURANCE", "insurance_company_name"),
    ("Filed in Cook County Circuit Court.", "Cook County Circuit Court", "court_name"),
    ("Filed in COOK COUNTY CIRCUIT COURT.", "COOK COUNTY CIRCUIT COURT", "court_name"),
    ("Admitted to Mercy General Hospital.", "Mercy General Hospital", "organization_name"),
])
def test_real_names_are_still_found_in_capitalised_or_upper_case(layer, text, value, entity):
    assert value in found(layer, text, entity)
