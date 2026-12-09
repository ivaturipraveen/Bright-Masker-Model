"""Loads the overlap-row spec (new_overlap.yaml) and builds named value generators for identifiers that contain a person's name
(emails, usernames, handles, profile URLs). Values come from the Faker and random.Random handed in, so builds are deterministic."""
from __future__ import annotations

import random
import re
from pathlib import Path

import yaml


class OverlapError(ValueError):
    pass


def named_generators(fake, rng: random.Random) -> dict:
    """name -> zero-argument callable returning an identifier built from a person's name."""
    def parts() -> tuple[str, str]:
        clean = lambda s: re.sub(r"[^a-z]", "", s.lower()) or "alex"
        return clean(fake.first_name()), clean(fake.last_name())

    def email() -> str:
        f, l = parts()
        local = rng.choice([f"{f}.{l}", f"{f}{l}", f"{f[0]}{l}", f"{f}_{l}", f"{l}.{f}", f"{f}.{l}{rng.randint(1, 99)}", f"{f}-{l}"])
        return f"{local}@{rng.choice(['example.com', 'mail.org', 'corp.net', 'company.io', 'gmail.com', 'outlook.com'])}"

    def username() -> str:
        f, l = parts()
        return rng.choice([f"{f}.{l}", f"{f}_{l}{rng.randint(1, 99)}", f"{f[0]}{l}", f"{f}{rng.randint(1970, 2005)}"])

    def url() -> str:
        f, l = parts()
        return rng.choice([f"https://www.linkedin.com/in/{f}-{l}", f"https://twitter.com/{f}{l}", f"https://github.com/{f}{l}",
                           f"https://example.com/people/{f}-{l}", f"https://www.facebook.com/{f}.{l}"])

    return {"name_email": email, "name_username": username, "name_handle": lambda: "@" + username(), "name_url": url}


def load_overlap(path: Path, known_ids: set[str]) -> list[dict]:
    """-> [{"template": str, "entities": {key: {"id": str, "gen": str|None}}}], validated against known entity ids."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    valid_gens = set(named_generators(__import__("faker").Faker(), random.Random(0)))
    out = []
    for n, it in enumerate(spec.get("templates", [])):
        tpl, ents = it.get("template", ""), it.get("entities", {})
        if set(re.findall(r"\{(\w+)\}", tpl)) != set(ents) or not ents:
            raise OverlapError(f"template {n}: placeholders {sorted(re.findall(r'{(\\w+)}', tpl))} do not match entities {sorted(ents)}")
        for key, e in ents.items():
            if e["id"] not in known_ids:
                raise OverlapError(f"template {n}: unknown entity id {e['id']!r}")
            if e.get("gen") and e["gen"] not in valid_gens:
                raise OverlapError(f"template {n}: unknown generator {e['gen']!r}")
        out.append({"template": tpl, "entities": {k: {"id": e["id"], "gen": e.get("gen")} for k, e in ents.items()}})
    return out
