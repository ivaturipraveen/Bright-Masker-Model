"""Proposed design (MASK_DESIGN=proposed): two buckets. Bucket A = entities marked `proof: true` in entities_config.yaml (regex with a
checksum or a strict structure); everything else is the model's call. The merger never deletes a model span, ranks spans with one fixed key
(same output whatever the input order), and decides overlap edges by evidence: a proven span keeps its exact edges and the other span keeps
only its leftover words, which are handed back for re-scoring instead of being masked blindly."""
import random

import pytest

from config import AppConfig, Config, ConfigValidationError
from models.schemas import DetectedSpan
from pipeline.proposed_merger import ProposedMerger

BUCKET_A = {"access_token", "bank_routing_number", "card_expiration_date", "card_track_data", "cookie_session_token", "credit_card_number",
            "crypto_wallet_address", "database_connection_string", "email_address", "iban", "imei", "ip_address",
            "national_id_cnpj", "national_id_cpf", "private_key", "url_with_pii", "vehicle_vin", "dea_number"}


@pytest.fixture(scope="module")
def cfg():
    return AppConfig(settings=Config(model_profile="nvidia"))


def span(text, value, eid, source="ner", conf=0.9, at=None):
    s = text.index(value) if at is None else at
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=eid, display_name=eid, confidence=conf,
                        source=source, detector="gliner" if source == "ner" else "regex", match_length=len(value))


def kept(result):
    return [(s.text, s.entity_id) for s in result[0]]


def test_bucket_a_is_the_provable_entities(cfg):
    assert cfg.proof_ids == BUCKET_A


def test_every_bucket_a_entity_has_a_regex(cfg):
    assert all(cfg.entities_by_id[e].patterns for e in cfg.proof_ids)


def test_design_defaults_to_current_and_can_be_switched(monkeypatch):
    monkeypatch.delenv("MASK_DESIGN", raising=False)
    assert AppConfig(settings=Config(model_profile="nvidia")).mask_design == "current"
    monkeypatch.setenv("MASK_DESIGN", "proposed")
    assert AppConfig(settings=Config(model_profile="nvidia")).mask_design == "proposed"


def test_an_unknown_design_fails_at_startup(monkeypatch):
    monkeypatch.setenv("MASK_DESIGN", "propsed")
    with pytest.raises(ConfigValidationError):
        AppConfig(settings=Config(model_profile="nvidia"))


@pytest.mark.parametrize("value,eid", [
    ("Sarah Mitchell", "physician_name"),          # today: deleted for lacking "Dr." in the span
    ("Sarah Mitchell", "medical_record_number"),   # today: deleted as an ID made of letters
    ("MX-99812", "merchant_id"),                   # today: deleted for lacking the "MID-" prefix
    ("Sarah Mitchell", "email_address"),           # today: deleted for lacking "@"
])
def test_a_model_span_is_never_deleted(cfg, value, eid):
    """Kept, or (when its label fails that label's check) handed back to be labelled again: never silently gone."""
    text = "The patient was seen by Sarah Mitchell on Monday. Merchant MX-99812 billed."
    merger = ProposedMerger()
    out = kept(merger.merge([span(text, value, eid)], cfg.entities_by_id, text))
    assert [v for v, _ in out] + [text[a:b] for a, b, _ in merger.rejected] == [value]


def test_a_bucket_a_regex_value_that_fails_its_checksum_is_vetoed(cfg):
    text = "Card 4111 1111 1111 1112 on file"                 # last digit breaks Luhn
    out = ProposedMerger().merge([span(text, "4111 1111 1111 1112", "credit_card_number", "pattern", 1.0)],
                                 cfg.entities_by_id, text)
    assert out == ([], [])


def test_a_proven_span_keeps_its_edges_and_the_rest_goes_back_for_rescoring(cfg):
    text = "Reset for user at 10.0.0.14, zip 94612."
    spans = [span(text, "10.0.0.14", "ip_address", "pattern", 1.0), span(text, "10.0.0.14, zip", "ip_address")]
    k, leftovers = ProposedMerger().merge(spans, cfg.entities_by_id, text)
    assert [(s.text, s.source) for s in k] == [("10.0.0.14", "pattern")]
    assert [(text[a:b], eid) for a, b, eid in leftovers] == [("zip", "ip_address")]


def test_punctuation_alone_is_not_a_leftover(cfg):
    text = "Mail ana@example.com, today"
    spans = [span(text, "ana@example.com", "email_address", "pattern", 1.0), span(text, "ana@example.com,", "email_address")]
    assert ProposedMerger().merge(spans, cfg.entities_by_id, text)[1] == []


def test_a_span_inside_a_better_one_adds_nothing(cfg):
    text = "Write to ana.lopez@example.com now"
    spans = [span(text, "ana.lopez@example.com", "email_address", "pattern", 1.0), span(text, "ana.lopez", "person_name")]
    assert ProposedMerger().merge(spans, cfg.entities_by_id, text) == (
        [spans[0]], [])


def test_separate_values_are_all_kept(cfg):
    text = "Sarah Mitchell, ana@example.com, 4111 1111 1111 1111"
    spans = [span(text, "Sarah Mitchell", "person_name"), span(text, "ana@example.com", "email_address", "pattern", 1.0),
             span(text, "4111 1111 1111 1111", "credit_card_number", "pattern", 1.0)]
    assert [v for v, _ in kept(ProposedMerger().merge(spans, cfg.entities_by_id, text))] == [
        "Sarah Mitchell", "ana@example.com", "4111 1111 1111 1111"]


def test_same_input_in_any_order_gives_the_same_answer(cfg):
    text = "Dr Sarah Mitchell (ana@example.com) paid with 4111 1111 1111 1111 from 10.0.0.14, ref MX-99812 in Oakland"
    spans = [span(text, "Dr Sarah Mitchell", "physician_name", conf=0.8), span(text, "Sarah Mitchell", "person_name", conf=0.8),
             span(text, "ana@example.com", "email_address", "pattern", 1.0), span(text, "ana", "person_name", conf=0.5),
             span(text, "4111 1111 1111 1111", "credit_card_number", "pattern", 1.0),
             span(text, "4111 1111 1111 1111 from", "bank_account_number", conf=0.7),
             span(text, "10.0.0.14", "ip_address", "pattern", 1.0), span(text, "10.0.0.14, ref", "ip_address", conf=0.6),
             span(text, "MX-99812", "merchant_id", conf=0.6), span(text, "MX-99812", "order_id", conf=0.6),
             span(text, "Oakland", "city_name", conf=0.9)]
    first = ProposedMerger().merge(list(spans), cfg.entities_by_id, text)
    rng = random.Random(7)
    for _ in range(100):
        rng.shuffle(spans)
        assert ProposedMerger().merge(list(spans), cfg.entities_by_id, text) == first


def test_equal_model_spans_are_decided_by_a_fixed_key_not_by_order(cfg):
    text = "ref MX-99812 today"
    a, b = span(text, "MX-99812", "merchant_id", conf=0.6), span(text, "MX-99812", "order_id", conf=0.6)
    assert kept(ProposedMerger().merge([a, b], cfg.entities_by_id, text)) == kept(
        ProposedMerger().merge([b, a], cfg.entities_by_id, text))


@pytest.mark.parametrize("name,good,bad", [
    ("iban", "GB82 WEST 1234 5698 7654 32", "GB82 WEST 1234 5698 7654 33"),      # ISO 13616 mod-97 example; last digit changed
    ("ip", "10.0.0.14", "10.0.0.256"),
    ("cnpj", "11.222.333/0001-81", "11.222.333/0001-82"),                         # mod-11 check digits
])
def test_new_checksums(name, good, bad):
    from pipeline.validators import VALIDATORS
    assert VALIDATORS[name](good) and not VALIDATORS[name](bad)


@pytest.mark.parametrize("eid,value", [("iban", "GB82 WEST 1234 5698 7654 33"), ("national_id_cnpj", "11.222.333/0001-82")])
def test_bucket_a_regex_values_with_a_bad_checksum_are_vetoed(cfg, eid, value):
    text = f"Account {value} on file"
    assert ProposedMerger().merge([span(text, value, eid, "pattern", 1.0)], cfg.entities_by_id, text) == ([], [])


def test_a_context_gated_label_without_its_words_becomes_its_fallback(cfg):
    """card_holder_name needs a card word nearby (yaml requires_context); without one the model span becomes person_name. Relabel, never drop."""
    text = "Please call Maria Lopez tomorrow"
    assert kept(ProposedMerger().merge([span(text, "Maria Lopez", "card_holder_name")], cfg.entities_by_id, text)) == [
        ("Maria Lopez", "person_name")]


def test_a_spaced_iban_is_found_by_the_bucket_a_regex(cfg):
    from pipeline.pattern_layer import PatternLayer
    PatternLayer._build_analyzer = lambda self: None
    layer = PatternLayer(cfg)
    for value in ("CH06 4583 8540 8373 0792 4", "PT60 5112 6503 7912 9150 9282 2", "GB82 WEST 1234 5698 7654 32", "GB82WEST12345698765432"):
        text = f"Transfer to {value} today."
        spans = layer._run_custom_patterns(text, frozenset({"iban"}))
        assert [s.text for s in ProposedMerger().merge(spans, cfg.entities_by_id, text)[0]] == [value], value


def test_a_key_with_an_empty_value_does_not_take_the_next_line(cfg):
    """`API_TOKEN=` with nothing after it must not capture the next line's key name (found by the self-check: 503 on .env-style rows)."""
    from pipeline.pattern_layer import PatternLayer
    PatternLayer._build_analyzer = lambda self: None
    token = "shpat_" + "4bd3a3056880ddd498d8b21367e9267f"      # made up; in two parts so secret scanners do not take it for a real key
    text = f"GITHUB_TOKEN=\nSLACK_BOT_TOKEN={token}"
    values = [s.text for s in PatternLayer(cfg)._run_custom_patterns(text, frozenset({"access_token"}))]
    assert not any("SLACK_BOT_TOKEN" in v for v in values) and token in values, values


def test_a_proven_value_inside_a_longer_proven_value_does_not_split_it(cfg):
    """postgresql://admin:PASS@host/db: the email regex also matches PASS@host. The connection string is the value; the email
    winning left 'postgresql://admin:' visible (caught by the self-check as a 503)."""
    text = "DSN postgresql://admin:OFVmTDg1iDYTqTVSIp@cache-01.internal:5432/app now"
    conn = "postgresql://admin:OFVmTDg1iDYTqTVSIp@cache-01.internal:5432/app"
    spans = [span(text, conn, "database_connection_string", "pattern", 1.0),
             span(text, "OFVmTDg1iDYTqTVSIp@cache-01.internal", "email_address", "pattern", 1.0)]
    assert kept(ProposedMerger().merge(spans, cfg.entities_by_id, text)) == [(conn, "database_connection_string")]


def test_dea_numbers_are_bucket_a_with_their_checksum(cfg):
    from pipeline.validators import VALIDATORS
    assert "dea_number" in cfg.proof_ids
    assert VALIDATORS["dea"]("BO3070567") and not VALIDATORS["dea"]("BO3070568")    # (3+7+5) + 2*(0+0+6) = 27 -> last digit 7
    text = "Prescriber BO3070567 signed; ref XO2498258 pending"
    spans = [span(text, "BO3070567", "dea_number", "pattern", 1.0), span(text, "XO2498258", "dea_number", "pattern", 1.0)]
    assert kept(ProposedMerger().merge(spans, cfg.entities_by_id, text)) == [("BO3070567", "dea_number")]


PHONE_TEXT = "Her phone number is 510-555-0148, thanks."


def test_a_model_label_that_fails_its_check_is_handed_back_not_kept(cfg):
    """The model calls a phone number an IMEI: the IMEI check (15 digits + Luhn) fails, so that label is never used for it."""
    merger = ProposedMerger()
    k, _ = merger.merge([span(PHONE_TEXT, "510-555-0148", "imei", conf=1.0)], cfg.entities_by_id, PHONE_TEXT)
    assert k == [] and [(PHONE_TEXT[a:b], e) for a, b, e in merger.rejected] == [("510-555-0148", "imei")]


def test_a_failed_check_loses_to_the_other_model_answer_even_with_a_better_priority(cfg):
    spans = [span(PHONE_TEXT, "510-555-0148", "imei", conf=1.0), span(PHONE_TEXT, "510-555-0148", "phone_number", conf=1.0)]
    merger = ProposedMerger()
    assert kept(merger.merge(spans, cfg.entities_by_id, PHONE_TEXT)) == [("510-555-0148", "phone_number")]
    assert merger.rejected == []                                   # the value is covered by the other answer


def test_a_model_value_that_passes_its_check_is_proven_like_a_regex_value(cfg):
    text = "Device 490154203237518 registered."
    spans = [span(text, "490154203237518", "imei", conf=0.6), span(text, "490154203237518", "device_identifier", conf=0.95)]
    assert kept(ProposedMerger().merge(spans, cfg.entities_by_id, text)) == [("490154203237518", "imei")]


def test_priority_never_breaks_a_tie_between_model_answers(cfg):
    """Same model score: the longer span wins, not the entity with the better yaml priority (street_address 2 beats zipcode 3 by priority)."""
    text = "Ship to 94612 Oakland now"
    spans = [span(text, "94612", "street_address", conf=0.8), span(text, "94612 Oakland", "zipcode", conf=0.8)]
    assert kept(ProposedMerger().merge(spans, cfg.entities_by_id, text))[0] == ("94612 Oakland", "zipcode")


def test_a_failed_check_with_a_proven_value_of_the_same_kind_inside_is_an_edge_problem(cfg):
    """Model 'IP' span with extra words around a proven IP: the label is right, only the edges are wrong -> leftovers, not a relabel."""
    text = "Reset for user at 10.0.0.14, zip 94612."
    merger = ProposedMerger()
    merger.merge([span(text, "10.0.0.14", "ip_address", "pattern", 1.0), span(text, "10.0.0.14, zip", "ip_address")], cfg.entities_by_id, text)
    assert merger.rejected == []


def test_the_proposed_design_needs_a_valid_fallback_for_failed_checks(monkeypatch, tmp_path):
    import yaml as _yaml
    from config import DEFAULT_ENTITIES_CONFIG
    doc = _yaml.safe_load(open(DEFAULT_ENTITIES_CONFIG)); doc["global"]["failed_check_fallback_entity"] = "no_such_entity"
    bad = tmp_path / "e.yaml"; bad.write_text(_yaml.safe_dump(doc))
    monkeypatch.setenv("MASK_DESIGN", "proposed")
    with pytest.raises(ConfigValidationError):
        AppConfig(settings=Config(model_profile="nvidia", entities_config_path=bad))


@pytest.mark.parametrize("parts, expected", [
    ([("Lisa", "first_name"), ("Williams", "last_name")], [("Lisa", "first_name"), ("Williams", "last_name")]),
    ([("Lisa", "first_name")], [("Lisa", "first_name"), ("Williams", "person_name")]),      # the rest of the name must not stay readable
    ([], [("Lisa Williams", "person_name")]),
])
def test_a_label_nobody_asked_for_only_covers_what_no_asked_label_covers(cfg, parts, expected):
    text = "Policy holder Lisa Williams reported water damage."
    spans = [span(text, "Lisa Williams", "card_holder_name", conf=1.0)] + [span(text, v, e, conf=0.6) for v, e in parts]
    assert kept(ProposedMerger().merge(spans, cfg.entities_by_id, text, last_resort=frozenset({"person_name"}))) == expected
    assert kept(ProposedMerger().merge(spans, cfg.entities_by_id, text)) == [("Lisa Williams", "person_name")]


def test_two_unasked_spans_over_one_name_never_overlap(cfg):
    text = "Policy holder Lisa Marie Williams reported water damage."
    spans = [span(text, "Lisa", "first_name", conf=0.6), span(text, "Lisa Marie Williams", "card_holder_name", conf=1.0),
             span(text, "Lisa Marie", "card_holder_name", conf=0.9)]
    assert kept(ProposedMerger().merge(spans, cfg.entities_by_id, text, last_resort=frozenset({"person_name"}))) == [
        ("Lisa", "first_name"), ("Marie Williams", "person_name")]


@pytest.mark.parametrize("value, is_expiry", [("09/27", True), ("11/2028", True), ("03/02/2026", False), ("June 15, 2024", False), ("2031", False)])
def test_only_a_month_and_year_can_be_a_card_expiry(cfg, value, is_expiry):
    text, merger = f"It is dated {value} on the form.", ProposedMerger()
    out = kept(merger.merge([span(text, value, "card_expiration_date")], cfg.entities_by_id, text))
    assert out == ([(value, "card_expiration_date")] if is_expiry else [])
    assert [text[a:b] for a, b, _ in merger.rejected] == ([] if is_expiry else [value])      # asked again, never dropped


BAD_CARD, BAD_VIN = "4111 1111 1111 1112", "1HGCM82633A004353"          # right shape, wrong check digit


@pytest.mark.parametrize("value, eid", [(BAD_CARD, "credit_card_number"), (BAD_VIN, "vehicle_vin")])
def test_the_model_keeps_its_label_on_a_value_of_the_right_shape(cfg, value, eid):
    """A mistyped card number is still a card number. A regex alone still needs the checksum, and the value is not proven: a surer model answer wins."""
    text = f"They wrote {value} on the form."
    merger = ProposedMerger()
    assert kept(merger.merge([span(text, value, eid)], cfg.entities_by_id, text)) == [(value, eid)] and merger.rejected == []
    assert merger.merge([span(text, value, eid, "pattern", 1.0)], cfg.entities_by_id, text) == ([], [])
    other = [span(text, value, eid, conf=0.6), span(text, value, "bank_account_number", conf=0.9)]
    assert kept(merger.merge(other, cfg.entities_by_id, text)) == [(value, "bank_account_number")]


def test_the_model_does_not_keep_a_card_label_on_a_phone_number(cfg):
    merger = ProposedMerger()
    assert merger.merge([span(PHONE_TEXT, "510-555-0148", "credit_card_number", conf=1.0)], cfg.entities_by_id, PHONE_TEXT)[0] == [] and merger.rejected


@pytest.mark.parametrize("url, proven", [
    ("https://ehr.example.net/records?mrn=2598963&dob=2024-06-14", True), ("https://a.example/x?lang=en&email=a%40b.example", True),
    ("https://img.example.com/view?scan=8&pt_name=Lee%2CAnn", True), ("https://pay.example.test/view?acct=0081&zip=94110", True), ("https://a.example/x?user_id=7", True),
    ("https://a.example/x?platform=web&latest=1", False), ("https://docs.example.org/guide/getting-started", False), ("https://www.example-clinic.test/services", False), ("https://shop.example/tours?category=cardio", False)])
def test_a_link_is_proven_private_only_when_it_carries_a_private_field(cfg, url, proven):
    text = f"See {url} for more"
    merger = ProposedMerger()
    assert kept(merger.merge([span(text, url, "url_with_pii", "pattern", 1.0)], cfg.entities_by_id, text)) == ([(url, "url_with_pii")] if proven else [])
    assert kept(merger.merge([span(text, url, "url_with_pii")], cfg.entities_by_id, text)) == [(url, "url_with_pii")]          # the model may still call any link private


def test_a_broken_proof_regex_fails_at_startup():
    from config import EntityConfig
    with pytest.raises(ValueError, match="proof_match"):
        EntityConfig(id="x", display_name="x", description="x", policy=["hipaa"], gliner_label="x", masking={"strategy": "redact", "format": "[X {n}]"}, proof_match="(")
