"""Generators and templates of the 17 Tier B entities (train_v3). Values are format-valid on purpose: Luhn for IMEI, check digits for
CPF and CNPJ, Base58Check for Bitcoin addresses and WIF keys, base64url JSON for JWTs. Word lists come from new_vocab.yaml; randomness
only from the Faker and random.Random passed in, so a build is deterministic. Every value fits the model's span width (tested)."""
from __future__ import annotations

import base64
import hashlib
import json
import random

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_UPPER_DIGITS = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
_ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def b58check(payload: bytes) -> str:
    raw = payload + hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    n, out = int.from_bytes(raw, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    return "1" * (len(raw) - len(raw.lstrip(b"\x00"))) + out


def luhn_check_digit(body: str) -> str:
    d = [int(c) for c in body][::-1]            # the check digit will sit to the right of body, so body's last digit is doubled
    return str((10 - (sum(d[1::2]) + sum(sum(divmod(2 * x, 10)) for x in d[0::2])) % 10) % 10)


def _check_digits(digits: list[int], weights: list[int]) -> int:
    r = sum(a * b for a, b in zip(digits, weights)) % 11
    return 0 if r < 2 else 11 - r


def tier_b(fake, rng: random.Random, v: dict) -> dict[str, dict]:
    """-> {entity id: {"generator": callable, "templates": [...]}}; `v` is the parsed new_vocab.yaml."""
    pick = rng.choice
    digits = lambda n: "".join(pick("0123456789") for _ in range(n))
    chars = lambda n, cs=_UPPER_DIGITS: "".join(pick(cs) for _ in range(n))
    hexs = lambda n: "".join(pick("0123456789abcdef") for _ in range(n))
    rbytes = lambda n: bytes(rng.randrange(256) for _ in range(n))
    b64 = lambda raw: base64.urlsafe_b64encode(raw).decode().rstrip("=")

    def imei() -> str:
        body = digits(14)
        full = body + luhn_check_digit(body)
        return pick([full, f"{full[:2]}-{full[2:8]}-{full[8:14]}-{full[14]}", f"{full[:8]} {full[8:14]} {full[14]}"])

    def cpf() -> str:
        while True:
            d = [rng.randrange(10) for _ in range(9)]
            if len(set(d)) > 1:
                break
        d.append((sum(a * b for a, b in zip(d, range(10, 1, -1))) * 10 % 11) % 10)
        d.append((sum(a * b for a, b in zip(d, range(11, 1, -1))) * 10 % 11) % 10)
        s = "".join(map(str, d))
        return pick([s, f"{s[:3]}.{s[3:6]}.{s[6:9]}-{s[9:]}"])

    def cnpj() -> str:
        d = [rng.randrange(10) for _ in range(8)] + [0, 0, 0, rng.randint(1, 9)]
        d.append(_check_digits(d, [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]))
        d.append(_check_digits(d, [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]))
        s = "".join(map(str, d))
        return pick([s, f"{s[:2]}.{s[2:5]}.{s[5:8]}/{s[8:12]}-{s[12:]}"])

    def wallet() -> str:
        return pick([lambda: b58check(b"\x00" + rbytes(20)), lambda: b58check(b"\x05" + rbytes(20)),
                     lambda: "bc1q" + chars(38, _BECH32), lambda: "0x" + hexs(40)])()

    def private_key() -> str:
        return pick([lambda: b58check(b"\x80" + rbytes(32)), lambda: b58check(b"\x80" + rbytes(32) + b"\x01"),
                     lambda: hexs(64), lambda: "0x" + hexs(64)])()

    def token() -> str:
        jwt = lambda: ".".join([b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()),
                                b64(json.dumps({"sub": digits(8), "exp": 1700000000 + rng.randint(0, 99999999)}).encode()), b64(rbytes(32))])
        return pick([jwt, lambda: "sk_live_" + chars(24, _ALNUM), lambda: "ghp_" + chars(36, _ALNUM),
                     lambda: f"xoxb-{digits(11)}-{digits(12)}-{chars(24, _ALNUM)}", lambda: "AKIA" + chars(16)])()

    def recovery() -> str:
        return pick([lambda: "-".join(chars(4) for _ in range(3)), lambda: digits(8), lambda: f"{chars(5)}-{chars(5)}",
                     lambda: f"{digits(4)} {digits(4)} {digits(4)}"])()

    def dsn() -> str:
        scheme = pick(["postgresql", "mysql", "mongodb", "redis", "mssql", "amqp"])
        return f"{scheme}://{pick(['admin', 'app', 'root', 'svc'])}:{chars(8, 'abcdefghjkmnpqrstuvwxyz23456789')}@{pick(['db', 'localhost', 'prod'])}/{pick(['users', 'orders', 'app'])}"

    def handle() -> str:
        return "@" + pick([fake.user_name(), fake.user_name().replace(".", "_"), fake.first_name().lower() + str(rng.randint(1, 99))])

    def serial() -> str:
        return pick(["", "SN", "S/N-", "C02"]) + chars(rng.randint(9, 12))

    def visa() -> str:
        letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        return pick([lambda: chars(1, letters) + digits(7), lambda: digits(8), lambda: chars(2, letters) + digits(6), lambda: digits(14)])()

    def birth_cert() -> str:
        return pick([lambda: f"BC-{rng.randint(1950, 2024)}-{digits(7)}", lambda: f"{digits(3)}-{rng.randint(1950, 2024)}-{digits(6)}",
                     lambda: f"{rng.randint(50, 99)}-{digits(6)}", lambda: digits(10)])()

    def dosage() -> str:
        return f"{pick(v['dosage_amounts'])} {pick(v['dosage_units'])} {pick(v['dosage_frequencies'])}"

    def union() -> str:
        return pick(v["trade_unions"]).replace("{n}", str(rng.randint(*v["union_local_range"])))

    return {
        "medical_condition": {"generator": lambda: pick(v["medical_conditions"]),
                              "templates": ["Diagnosis: {value}", "Medical condition: {value}", "The patient has been treated for {value}.", "History of {value}.",
                                            "Primary diagnosis - {value}", "She was diagnosed with {value} last spring.", "Chronic conditions: {value}",
                                            "Referred for follow-up of {value}.", "Reason for visit: {value}", "He lives with {value} and takes daily medication."]},
        "medical_procedure": {"generator": lambda: pick(v["medical_procedures"]),
                              "templates": ["Procedure: {value}", "Scheduled procedure - {value}", "The patient underwent {value} in March.", "Past surgical history: {value}",
                                            "Pre-authorisation requested for {value}.", "Operation performed: {value}", "She is recovering after {value}.",
                                            "Billing code description: {value}", "Booked for {value} next Tuesday.", "Procedures on file: {value}"]},
        "medication_dosage": {"generator": dosage,
                              "templates": ["Dosage: {value}", "Take {value}.", "Prescribed {value} for the patient.", "Dose and frequency - {value}",
                                            "The dosage was changed to {value}.", "Sig: {value}", "Instructions: {value}, do not exceed.",
                                            "Medication dosage on the chart: {value}", "Recommended dose is {value}."]},
        "marital_status": {"generator": lambda: pick(v["marital_statuses"]),
                           "templates": ["Marital status: {value}", "Status: {value}", "The applicant is {value}.", "Civil status - {value}",
                                         "Declared marital status is {value}.", "On the form she ticked {value}.", "Relationship status: {value}",
                                         "Customer reports being {value}.", "Marital status (self-reported): {value}", "Household: {value}"]},
        "trade_union_membership": {"generator": union,
                                   "templates": ["Trade union membership: {value}", "Union member of {value}", "He is a member of {value}.", "Union affiliation - {value}",
                                                 "Dues are paid to {value}.", "Represented by {value} in the dispute.", "Employee belongs to {value}.",
                                                 "Union: {value}", "She joined {value} in 2019."]},
        "social_media_handle": {"generator": handle,
                                "templates": ["Twitter: {value}", "Instagram handle: {value}", "Follow me on social media at {value}.", "Social handle - {value}",
                                              "TikTok: {value}", "Tag us at {value}.", "Contact on X: {value}", "Reach out via {value} for details.",
                                              "Profile name {value} was reported."]},
        "crypto_wallet_address": {"generator": wallet,
                                  "templates": ["Wallet address: {value}", "Send payment to {value}.", "BTC address - {value}", "Deposit address: {value}",
                                                "Crypto wallet {value} received the transfer.", "Please transfer funds to {value}.", "ETH wallet: {value}",
                                                "Withdrawal to {value} is pending.", "Our donation address is {value}."]},
        "private_key": {"generator": private_key,
                        "templates": ["Private key: {value}", "Never share your private key {value}.", "Wallet private key - {value}", "Exported key: {value}",
                                      "The leaked private key was {value}.", "Secret key: {value}", "Seed export contained {value}.",
                                      "Key material {value} must be rotated.", "WIF: {value}"]},
        "access_token": {"generator": token,
                         "templates": ["Authorization: Bearer {value}", "Access token: {value}", "API token - {value}", "Use the token {value} to authenticate.",
                                       "The bearer token {value} expired.", "Token: {value}", "Revoke {value} immediately.",
                                       "Leaked credential {value} was found in the log.", "Session token {value} was issued."]},
        "recovery_code": {"generator": recovery,
                          "templates": ["Recovery code: {value}", "Backup code - {value}", "Your account recovery code is {value}.",
                                        "Use backup code {value} if you lose your phone.", "Recovery key: {value}", "One-time recovery code {value} was used.",
                                        "Save this recovery code: {value}", "Emergency access code: {value}", "Reset code {value} expires soon."]},
        "database_connection_string": {"generator": dsn,
                                       "templates": ["Connection string: {value}", "DATABASE_URL={value}", "Connect with {value}.", "The config contains {value}.",
                                                     "db.uri = {value}", "Found credentials in {value} in the repository.", "Datasource URL - {value}",
                                                     "Set the connection to {value} before deploy.", "Leaked DSN: {value}"]},
        "imei": {"generator": imei,
                 "templates": ["IMEI: {value}", "Device IMEI - {value}", "The phone with IMEI {value} was reported stolen.", "IMEI number: {value}",
                               "Blacklist IMEI {value}.", "Handset {value} is locked.", "Dial *#06# to read the IMEI ({value}).",
                               "Registered device IMEI {value}.", "Insurance claim for IMEI {value}."]},
        "device_serial_number": {"generator": serial,
                                 "templates": ["Serial number: {value}", "S/N: {value}", "Device serial - {value}", "The laptop with serial {value} was returned.",
                                               "Serial No. {value}", "Asset serial {value} is under warranty.", "Please quote serial number {value}.",
                                               "Hardware serial: {value}", "Unit {value} failed inspection."]},
        "visa_number": {"generator": visa,
                        "templates": ["Visa number: {value}", "Visa document number - {value}", "Her visa {value} is valid until June.", "Visa no. {value}",
                                      "The travel visa number is {value}.", "Entry visa {value} was issued in Berlin.", "Visa control number: {value}",
                                      "Application approved under visa {value}.", "Please enter your visa number ({value})."]},
        "birth_certificate_number": {"generator": birth_cert,
                                     "templates": ["Birth certificate number: {value}", "Birth certificate no. {value}", "Certificate of birth - {value}",
                                                   "The birth certificate {value} was submitted.", "Registry number on the birth certificate: {value}",
                                                   "Attach birth certificate {value} to the application.", "Birth record {value} was verified.",
                                                   "Her birth certificate number is {value}.", "Document: birth certificate {value}"]},
        "national_id_cpf": {"generator": cpf,
                            "templates": ["CPF: {value}", "CPF number - {value}", "Brazilian taxpayer id (CPF) {value}.", "Customer CPF is {value}.",
                                          "Informe o CPF: {value}", "CPF do titular: {value}", "The CPF {value} was rejected.", "Registered under CPF {value}.",
                                          "Cadastro de Pessoa Fisica {value}"]},
        "national_id_cnpj": {"generator": cnpj,
                             "templates": ["CNPJ: {value}", "CNPJ number - {value}", "Company registration (CNPJ) {value}.", "The supplier's CNPJ is {value}.",
                                           "Informe o CNPJ: {value}", "CNPJ da empresa: {value}", "Invoice issued to CNPJ {value}.", "Registered under CNPJ {value}.",
                                           "Cadastro Nacional da Pessoa Juridica {value}"]},
    }
