"""Precision batches. Every text below is a snippet of a real validation_v5 row (id in the comment):
the false masks the old patterns produced and the true values that must stay masked."""
import pytest

from config import AppConfig
from pipeline.pattern_layer import PatternLayer


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex patterns only: no Presidio / spaCy needed
    return PatternLayer(AppConfig())


def found(layer, entity_id, text):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == entity_id]


# ---- B1: case per pattern (RC1) -------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "NOW, THEREFORE, in consideration of the mutual covenants",                       # v5-public-gfin-00940
    "please remove my iris data from the gym check-in system, the reference",         # v5-generated-V4G-00449
    "Mid-year check-in: 3.5 out of 5. Goals for Q3",                                  # v5-generated-V4G-00674
    "nothing to do with the court or otherwise, or on the road. Springfield, or",     # words in/or/id, never a state
])
def test_us_state_does_not_mask_in_or_id(layer, text):
    assert found(layer, "us_state", text) == []


@pytest.mark.parametrize("text,value", [
    ("4927 Brightwater Drive, El Paso, TX 79961\nDEA BC8619833", "TX"),                # v5-generated-V4G-00604 (#0)
    ("Lake Carlport, AL\nMachine-Readable Zone", "AL"),                                 # v5-public-gen-98d24500f7f5 (#1)
    ("lives at 1124 Greenwood Terrace in Asheville, NC, 28801.", "NC"),                # v5-public-kiji-01274 (#1)
    ("Visiting Perth, WA 6000. She showed me", "WA"),                                 # v5-public-kiji-01077 (#1)
])
def test_us_state_still_masks_codes_after_city(layer, text, value):
    assert value in found(layer, "us_state", text)


def test_employment_history_role_value_needs_a_capital_letter(layer):
    # v5-public-tab-001-60735-6022: "position in the case" -> 'in the case' was masked as a job title
    assert found(layer, "employment_history", "to clarify its position in the case. The court did not") == []
    assert "Claims Adjuster" in " ".join(found(layer, "employment_history", "Job title: Claims Adjuster, Meridian Staffing"))


# ---- B2: ID values need a digit (RC2) ------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "Credit Card Number: 5528005568471701, Medical Record Number: MRN-808817, Social",   # v5-public-gen-01467c8262a8: "Number:" is not an id
    "Please fill in:\n- Date of Birth:\n- Medical Record Number:\n\nAuthorization\n\nI, Eitan Levi",   # v5-public-nem-76c69d789be1
    "The medical record number associated with this immunization record",               # v5-public-nem-1772db75b10f
])
def test_mrn_keyword_does_not_mask_the_word_number(layer, text):
    assert [v for v in found(layer, "medical_record_number", text) if not any(c.isdigit() for c in v)] == []


@pytest.mark.parametrize("text,value", [
    ("Name: Shirley Weaver\nDate of Birth: 1994-06-14\nMedical Record Number: MRN-233872", "MRN-233872"),   # v5-public-gen-06884edd7c93
    ("MEDICAL RECORD# MED14654252 was on file", "MED14654252"),
    ("Patient ID: 0002753918 admitted", "0002753918"),
])
def test_mrn_value_with_digits_still_masked(layer, text, value):
    assert value in found(layer, "medical_record_number", text)


def test_device_identifier_does_not_mask_entifier(layer):
    # v5-public-gen-ece1fc470fb0: "Device Identifier: 456210571504807" made 'entifier' a device id (ID matched inside Identifier)
    text = "Customer ID: C161-2018-702, Device Identifier: 456210571504807, Date of Birth"
    hits = found(layer, "device_identifier", text)
    assert "entifier" not in hits and "456210571504807" in hits


def test_insurance_policy_word_after_keyword_not_masked(layer):
    # v5-public-gfin-00896 / -00327: "insurance coverage" -> 'coverage' was a policy number
    for text in ("the terms and conditions of the auto insurance coverage for the Policyholder.",
                 "the value of health insurance coverage.\n\nCost-Saving"):
        assert found(layer, "insurance_policy_number", text) == []
    assert "HL-445-2210" in found(layer, "insurance_policy_number", "INSURANCE POLICY ID: HL-445-2210")


def test_password_keyword_followed_by_a_plain_word_not_masked(layer):
    # v5-public-nem-6efb55ae3df9: "the password will be River42&." -> 'will' was a password (pattern #1)
    assert "will" not in found(layer, "password", "installation will be christiantaylor and the password will be River42&.")
    assert any("H9$kLp4mQzX2" in v for v in found(layer, "password", "e temporary password H9$kLp4mQzX2.\n3. Create"))


# ---- B3: keywords end on a word edge, and the values they used to cover by accident are found on purpose (RC3) -------
def test_weighted_asset_not_a_physical_characteristic(layer):
    # v5-public-gfin-00662: "Risk-Weighted Asset" -> 'ed Asset' was a physical characteristic (Weight + ed)
    text = 'Regulatory Risk-Weighted Exposure Amount", "Regulatory Risk-Weighted Asset", "Regulatory Risk-Weighted As'
    assert found(layer, "physical_characteristics", text) == []


def test_positioning_not_a_job_title(layer):
    # v5-public-gfin-01336: "market positioning, and strategies" -> 'ing' was a job title (position + ing)
    assert found(layer, "employment_history", "our company's activities, market positioning, and strategies for enhancing") == []


@pytest.mark.parametrize("text,value", [
    ("she's about 5'10\" with receding hairline and missing front tooth, last seen in a red jacket", "receding hairline"),  # v5-generated-V4G-01796
    ("she's about 5'10\" with receding hairline and missing front tooth, last seen in a red jacket", "missing front tooth"),
    ("Victim recalled the attacker had pierced left eyebrow and thinning brown hair.", "pierced left eyebrow"),            # v5-generated-V4G-01824
    ("Victim recalled the attacker had pierced left eyebrow and thinning brown hair.", "thinning brown hair"),
    ("WANTED PERSON FILE: 2015-FUG-8843\nDESCRIPTION: 5 ft 3 in, 231 lb, pierced left eyebrow", "pierced left eyebrow"),    # v5-generated-V4G-01181
])
def test_distinguishing_marks_still_masked(layer, text, value):
    assert value in found(layer, "physical_characteristics", text)


def test_device_identifier_keyword_edge_gives_the_real_value(layer):
    # v5-public-gen-faa556f0c40c
    assert found(layer, "device_identifier", "Date Installed: 1950-05-03, Device Identifier: 911735040103831, Location: B").count("911735040103831") >= 1


# ---- password#1 `needs_digit` was too narrow -------------------------------------------------------------
# v5 evidence (7,788 rows): 503 gold password values, 23 without a digit, and 22 of those hold a symbol or an inner capital
# (Raining#CatsDogs, xXyYzZxXyYzZ); the only plain letters-only gold value is 1. After the word "password" with no separator,
# 57 plain English words are NOT passwords (manager 8, reset 8, will 4, secure 3, ...).
@pytest.mark.parametrize("text,value", [
    ("my password Sunshine! was reset", "Sunshine!"),            # symbol, no digit (HEAD masked it, review R7)
    ("password Sunset#RiverWind stored", "Sunset#RiverWind"),    # symbol + inner capital, gold shape in v5
    ("password xXyYzZxXyYzZ ok", "xXyYzZxXyYzZ"),                # inner capitals only (v5 gold value)
    ("password hunter2 ok", "hunter2"),                          # digit (unchanged)
])
def test_password_without_separator_masks_a_value_that_looks_like_a_password(layer, text, value):
    assert value in found(layer, "password", text)


@pytest.mark.parametrize("text", [
    pytest.param("password manager is installed", marks=pytest.mark.xfail(strict=True, reason="the fitted non_secret_words list was removed; spaCy stop words do not contain this word, so it is masked (accepted cost, by design: no fitted word lists)")), pytest.param("password reset link", marks=pytest.mark.xfail(strict=True, reason="the fitted non_secret_words list was removed; spaCy stop words do not contain this word, so it is masked (accepted cost, by design: no fitted word lists)")), "password will be",
    pytest.param("password secure storage", marks=pytest.mark.xfail(strict=True, reason="the fitted non_secret_words list was removed; spaCy stop words do not contain this word, so it is masked (accepted cost, by design: no fitted word lists)")),   # v5 negatives, plain words
])
def test_password_without_separator_ignores_plain_words(layer, text):
    assert found(layer, "password", text) == []


@pytest.mark.parametrize("text", [
    "VERIFY CALLER WITH PASSWORD BEFORE RELEASING",          # v5-generated-V4G-01312: ALL CAPS is not an inner capital
    pytest.param("All applications must be password protected. The", marks=pytest.mark.xfail(strict=True, reason="the fitted non_secret_words list was removed; spaCy stop words do not contain this word, so it is masked (accepted cost, by design: no fitted word lists)")),       # v5-public-nem-ab6cfc5d24b5: a trailing full stop is not a symbol
    pytest.param("Always keep your password secure. For any questions", marks=pytest.mark.xfail(strict=True, reason="the fitted non_secret_words list was removed; spaCy stop words do not contain this word, so it is masked (accepted cost, by design: no fitted word lists)")),    # v5-public-nem-d7493407c60a
])
def test_password_trait_ignores_all_caps_words_and_sentence_punctuation(layer, text):
    assert found(layer, "password", text) == []


# ---- leak-averse rule: mask any value after the keyword unless it is a listed non-password word --------------
@pytest.mark.parametrize("text, value", [
    ("the wifi password letmein", "letmein"), ("pwd qwerty", "qwerty"), ("admin password changeme", "changeme"),
    ("password iloveyou", "iloveyou"), ("temporary password Bluebird", "Bluebird"), ("password blue-sky-green", "blue-sky-green"),
    ("password correcthorsebatterystaple", "correcthorsebatterystaple"),
])
def test_password_after_the_keyword_is_masked_unless_listed(layer, text, value):
    assert value in found(layer, "password", text)
