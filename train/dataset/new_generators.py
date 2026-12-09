"""Value generators and templates for the new entities (train_v3). Same shape as ENTITY_DEFS in generate_data.py
({"generator": callable, "templates": [...]}), but kept out of that 14,876-line file (BM-029). Randomness comes from the
Faker instance and random.Random handed in by the builder, so a build is deterministic."""
from __future__ import annotations

import random
from pathlib import Path

import yaml
from tier_b_generators import tier_b

VOCAB = Path(__file__).resolve().parent / "new_vocab.yaml"


def build_defs(fake, rng: random.Random, ids: set[str]) -> dict[str, dict]:
    """Definitions for the registry entities in `ids` that have a generator (all of Tier B, the name parts, and the Tier A
    entities whose Nemotron rows alone are too few)."""

    v = yaml.safe_load(VOCAB.read_text(encoding="utf-8"))

    def unique_id() -> str:
        kind = rng.randrange(4)
        if kind == 0:
            return str(fake.uuid4())
        if kind == 1:
            v = [rng.choice("0123456789abcdef") for _ in range(rng.randint(10, 16))]
            v[rng.randrange(len(v))] = rng.choice("0123456789")
            return "".join(v)
        if kind == 2:
            return f"{rng.choice(['UID', 'REF', 'TRK', 'ID'])}-{rng.randint(100000, 99999999)}"
        v = [rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(rng.randint(8, 12))]
        v[rng.randrange(len(v))] = rng.choice("23456789")        # a code with no digit would read as a word
        return "".join(v)

    all_defs = {
        "sexual_orientation": {"generator": lambda: rng.choice(v["sexual_orientations"]),
                               "templates": ["Sexual orientation: {value}", "Orientation: {value}", "Self-reported sexual orientation: {value}",
                                             "The respondent identifies as {value}.", "Sexuality - {value}", "Survey answer (orientation): {value}",
                                             "He told the counsellor he is {value}.", "Declared orientation is {value}; no further details were given.",
                                             "Orientation on the intake form: {value}"]},
        "unique_id": {"generator": unique_id,
                      "templates": ["Unique ID: {value}", "Unique identifier: {value}", "UID: {value}", "Record unique id {value} was created today.",
                                    "Please quote unique identifier {value} in all correspondence.", "Case file uid - {value}",
                                    "The unique id for this record is {value}.", "Lookup key (unique id): {value}", "Assigned a unique identifier of {value} on intake."]},
        "first_name": {"generator": fake.first_name,
                       "templates": ["First Name: {value}", "First name: {value}", "Given name: {value}", "Forename: {value}",
                                     "Applicant first name: {value}", "Please enter your first name ({value})", "Preferred first name - {value}",
                                     "Customer given name: {value}", "Patient first name: {value}", "Hi {value}, thanks for calling."]},
        "last_name": {"generator": fake.last_name,
                      "templates": ["Last Name: {value}", "Last name: {value}", "Surname: {value}", "Family name: {value}",
                                    "Applicant last name: {value}", "Please enter your last name ({value})", "Maiden surname - {value}",
                                    "Customer family name: {value}", "Patient last name: {value}", "Mrs. {value} is on the line."]},
    }
    all_defs.update(tier_b(fake, rng, v))
    return {k: d for k, d in all_defs.items() if k in ids}
