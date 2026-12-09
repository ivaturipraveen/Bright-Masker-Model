"""Tier B generators (T4, T5): 17 new entities with realistic, format-valid values. Validators below are written independently of the
generators (Luhn, CPF/CNPJ check digits, Base58Check, base64url) so these tests are not circular.
Run: .venv/bin/python -m pytest tests/test_tier_b_generators.py -q"""
import base64
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import pytest
import yaml
from faker import Faker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train" / "dataset"))
from dataset_core import tokenize  # noqa: E402
from new_entities import load_registry  # noqa: E402
from new_generators import build_defs  # noqa: E402

REG = load_registry(ROOT / "train/dataset/new_entities.yaml")
TIER_B = sorted(e["id"] for e in REG if e["tier"] == "B")
MAX_WIDTH = json.loads((ROOT / "models/pii_gliner/gliner_config.json").read_text())["max_width"] if (ROOT / "models/pii_gliner/gliner_config.json").exists() else 12
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def defs(seed=1):
    fake = Faker("en_US")
    fake.seed_instance(seed)
    return build_defs(fake, random.Random(seed), set(TIER_B))


def sample(eid, n=300, seed=1):
    g = defs(seed)[eid]["generator"]
    return [g() for _ in range(n)]


def luhn_ok(s):
    d = [int(c) for c in s][::-1]
    return (sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0


def b58check_ok(s):
    n = 0
    for c in s:
        n = n * 58 + B58.index(c)
    raw = b"\x00" * (len(s) - len(s.lstrip("1"))) + n.to_bytes((n.bit_length() + 7) // 8, "big")
    return hashlib.sha256(hashlib.sha256(raw[:-4]).digest()).digest()[:4] == raw[-4:]


def cpf_ok(s):
    d = [int(c) for c in re.sub(r"\D", "", s)]
    if len(d) != 11 or len(set(d)) == 1:
        return False
    for n in (9, 10):
        v = sum(d[i] * (n + 1 - i) for i in range(n)) * 10 % 11 % 10
        if v != d[n]:
            return False
    return True


def cnpj_ok(s):
    d = [int(c) for c in re.sub(r"\D", "", s)]
    if len(d) != 14 or len(set(d)) == 1:
        return False
    for n, w in ((12, [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]), (13, [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2])):
        r = sum(a * b for a, b in zip(d, w)) % 11
        if d[n] != (0 if r < 2 else 11 - r):
            return False
    return True


def test_all_seventeen_tier_b_entities_have_definitions():
    assert len(TIER_B) == 17 and set(defs()) == set(TIER_B)


@pytest.mark.parametrize("eid", TIER_B)
def test_templates_values_and_determinism(eid):
    d = defs()[eid]
    assert len(d["templates"]) >= 9 and all(t.count("{value}") == 1 for t in d["templates"])
    vals = sample(eid)
    assert all(isinstance(v, str) and v and v == v.strip() for v in vals)
    assert vals == sample(eid) and vals != sample(eid, seed=2)


@pytest.mark.parametrize("eid", TIER_B)
def test_every_value_fits_the_models_span_width(eid):
    for v in sample(eid):
        assert len(tokenize(v)) <= MAX_WIDTH, (eid, v)


@pytest.mark.parametrize("eid", [e for e in TIER_B if e not in ("marital_status",)])
def test_open_ended_entities_produce_many_distinct_values(eid):
    assert len(set(sample(eid))) >= (8 if eid in ("trade_union_membership",) else 40)


def test_imei_is_15_digits_with_a_valid_luhn_check():
    for v in sample("imei"):
        digits = re.sub(r"\D", "", v)
        assert len(digits) == 15 and luhn_ok(digits), v


def test_cpf_and_cnpj_have_valid_check_digits_in_both_formats():
    cpf, cnpj = sample("national_id_cpf"), sample("national_id_cnpj")
    assert all(cpf_ok(v) for v in cpf) and all(cnpj_ok(v) for v in cnpj)
    assert any(re.fullmatch(r"\d{3}\.\d{3}\.\d{3}-\d{2}", v) for v in cpf) and any(re.fullmatch(r"\d{11}", v) for v in cpf)
    assert any(re.fullmatch(r"\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}", v) for v in cnpj) and any(re.fullmatch(r"\d{14}", v) for v in cnpj)


def test_crypto_wallets_cover_btc_legacy_bech32_and_eth_with_valid_checksums_where_defined():
    vals = sample("crypto_wallet_address", 400)
    legacy = [v for v in vals if v[0] in "13"]
    assert legacy and all(b58check_ok(v) for v in legacy)
    assert any(v.startswith("bc1") for v in vals) and any(re.fullmatch(r"0x[0-9a-fA-F]{40}", v) for v in vals)


def test_private_keys_are_wif_with_valid_checksum_or_64_hex():
    vals = sample("private_key", 300)
    wif = [v for v in vals if v[0] in "5KL" and len(v) <= 52]
    assert wif and all(b58check_ok(v) for v in wif)
    assert any(re.fullmatch(r"(0x)?[0-9a-f]{64}", v) for v in vals)


def test_access_tokens_include_valid_jwt_shapes_and_prefixed_api_keys():
    vals = sample("access_token", 400)
    jwts = [v for v in vals if v.startswith("eyJ")]
    assert jwts
    for j in jwts:
        h, p, s = j.split(".")
        for part in (h, p):
            json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    assert any(re.match(r"(sk_live_|ghp_|xoxb-|AKIA)", v) for v in vals)


def test_dosage_has_an_amount_and_a_unit():
    assert all(re.search(r"\d", v) and re.search(r"\b(mg|mcg|g|ml|units|IU)\b", v) for v in sample("medication_dosage"))


def test_social_handles_start_with_at_and_have_no_spaces():
    assert all(v.startswith("@") and " " not in v and len(v) >= 4 for v in sample("social_media_handle"))


def test_database_connection_strings_embed_a_scheme_and_stay_within_span_width():
    vals = sample("database_connection_string")
    assert all(re.match(r"(postgres(ql)?|mysql|mongodb(\+srv)?|redis|mssql|amqp)://", v) for v in vals)


def test_every_closed_vocabulary_is_in_the_yaml_not_in_code():
    vocab = yaml.safe_load((ROOT / "train/dataset/new_vocab.yaml").read_text(encoding="utf-8"))
    for k in ("medical_conditions", "medical_procedures", "marital_statuses", "sexual_orientations", "trade_unions"):
        assert len(vocab[k]) == len(set(vocab[k])) >= 7
    assert set(sample("marital_status")) <= set(vocab["marital_statuses"])
