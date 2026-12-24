"""The bare `word_word` username pattern masked FIELD NAMES (`provider_npi`, `panel_status`, `member_id`) in
JSON, SQL and key/value text: 344 false masks on the 3,840 test rows, 372 on the calibration half, against 0 and 1 gold usernames that sit in
key position. A name followed by `:` or `=` is a key, not a person's login; a real username used as a value is still found."""
import pytest

from config import AppConfig
from pipeline.pattern_layer import PatternLayer


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None          # regex only
    return PatternLayer(AppConfig())


def usernames(layer, text):
    return sorted({text[s.start:s.end] for s in layer._run_custom_patterns(text) if s.entity_id == "username"})


@pytest.mark.parametrize("text", [
    'provider_npi: 1234567890',
    '{"provider_npi": "1234567890", "panel_status": "ok"}',
    "panel_status = active",
    "claim_line=7 audit_log=on",
    "member_id: A123",
])
def test_a_field_name_in_key_position_is_not_a_username(layer, text):
    assert usernames(layer, text) == []


@pytest.mark.parametrize("text,value", [
    ("Posted by avontae_coder yesterday", "avontae_coder"),
    ("Thanks lucky_dublin21 for the help", "lucky_dublin21"),
    ("Contact eitan_levy about it.", "eitan_levy"),
    ("Mentioned: tw_andrea479, see the thread", "tw_andrea479"),          # a colon BEFORE the name is fine, only one right after it is a key
])
def test_a_username_used_as_a_value_is_still_found(layer, text, value):
    assert value in usernames(layer, text)
