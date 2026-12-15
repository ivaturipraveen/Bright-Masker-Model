"""Name rows for train_v3: the name shapes that the old training data never contained (comma lists, "Last, First",
initials, suffixes, titles), in two labelling modes. Contexts and counts come from config; nothing is tuned here.

  mode "full"  : every name is one `person_name` span (the production label)
  mode "parts" : first_name and last_name spans (owner decision D2, 2026-12-09; no middle name)

Spans never include the separator (comma, "and"), nor a title ("Dr."); initials and suffixes are inside the name span.
"""
from __future__ import annotations

import random

SHAPES = ("plain", "list", "last_first", "initial", "suffix", "title")
SUFFIXES = ("Jr.", "Sr.", "II", "III", "IV")
TITLES = ("Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Mx.")
CONTEXTS = {                                  # {n} is replaced by the rendered names; text around it carries no PII
    "plain": ("Contact {n} about the renewal.", "Signed by {n}.", "Patient: {n}", "Account holder is {n}, per the file.",
              "Please ask {n} to call back.", "The reservation is under {n}.", "Dear {n},", "{n} joined the call late."),
    "list": ("Attendees: {n}.", "Cc: {n}", "Present at the meeting: {n}.", "Beneficiaries listed are {n}.",
             "Witnesses: {n}", "The following people signed: {n}."),
    "last_first": ("Name: {n}", "Patient (last, first): {n}", "Roster entry - {n}", "Listed as {n} in the register."),
    "initial": ("Prepared by {n}.", "Author: {n}", "Reviewed by {n} on Friday.", "Submitted by {n}."),
    "suffix": ("Account owner: {n}", "Letter addressed to {n}.", "Please confirm with {n}.", "Beneficiary {n} was notified."),
    "title": ("Appointment with {n} at noon.", "Please ask {n} to sign here.", "Referred by {n}.", "Message for {n}: call back."),
}
MODES = ("full", "parts")


def _person(rng: random.Random, fake, shape: str) -> list[tuple[str, str | None]]:
    """-> segments [(text, part)] of ONE name, part in {first, last, None(filler)}; the caller maps parts to labels."""
    first, last = fake.first_name(), fake.last_name()
    if shape == "initial":
        return [(first[0] + ".", "first"), (" ", None), (last, "last")]
    if shape == "suffix":
        return [(first, "first"), (" ", None), (f"{last} {rng.choice(SUFFIXES)}", "last")]
    return [(first, "first"), (" ", None), (last, "last")]


def _render(names: list[list[tuple[str, str | None]]], seps: list[str], mode: str, prefix_title: str | None = None,
            last_first: bool = False) -> tuple[str, list[tuple[int, int, str]]]:
    out, spans, pos = [], [], 0

    def emit(t: str) -> int:
        nonlocal pos
        out.append(t)
        pos += len(t)
        return pos - len(t)

    for i, segs in enumerate(names):
        if i:
            emit(seps[i - 1])
        if prefix_title:
            emit(prefix_title + " ")
        if last_first:                                   # "Smith, John": two spans in either mode, comma outside
            first = next(t for t, p in segs if p == "first")
            last = next(t for t, p in segs if p == "last")
            s1 = emit(last)
            emit(", ")
            s2 = emit(first)
            spans += [(s1, s1 + len(last), "last_name" if mode == "parts" else "person_name"),
                      (s2, s2 + len(first), "first_name" if mode == "parts" else "person_name")]
            continue
        start = pos
        part_pos = []
        for t, p in segs:
            at = emit(t)
            if p:
                part_pos.append((at, at + len(t), p))
        if mode == "full":
            spans.append((start, pos, "person_name"))
        else:
            spans += [(a, b, "first_name" if p == "first" else "last_name") for a, b, p in part_pos]
    return "".join(out), spans


def context_pools(holdout_fraction: float, rng: random.Random) -> tuple[dict, dict]:
    """Split each shape's contexts into (train, dev) pools; dev keeps whole contexts unseen in training (BM-026)."""
    train, dev = {}, {}
    for shape in SHAPES:
        ctxs = list(CONTEXTS[shape])
        rng.shuffle(ctxs)
        k = max(1, round(len(ctxs) * holdout_fraction))
        dev[shape], train[shape] = ctxs[:k], ctxs[k:]
    return train, dev


def name_row(rng: random.Random, fake, mode: str) -> tuple[str, list[tuple[int, int, str]], str]:
    """One training row: (text, [(start, end, label)], shape)."""
    return name_row_ctx(rng, fake, mode)[:3]


def name_row_ctx(rng: random.Random, fake, mode: str, pools: dict | None = None) -> tuple[str, list[tuple[int, int, str]], str, str]:
    """Like name_row, restricted to the contexts of `pools` (shape -> contexts) and also returns the context used."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    shape = rng.choice(SHAPES)
    if shape == "list":
        k = rng.randint(3, 5)
        names = [_person(rng, fake, "plain") for _ in range(k)]
        while len({"".join(t for t, _ in n) for n in names}) < k:      # a list of identical names teaches nothing
            names = [_person(rng, fake, "plain") for _ in range(k)]
        seps = [", "] * (k - 2) + [rng.choice([" and ", ", and "])]
        body, spans = _render(names, seps, mode)
    elif shape == "last_first":
        k = rng.randint(1, 3)
        names = [_person(rng, fake, "plain") for _ in range(k)]
        body, spans = _render(names, ["; "] * (k - 1), mode, last_first=True)
    elif shape == "title":
        body, spans = _render([_person(rng, fake, "plain")], [], mode, prefix_title=rng.choice(TITLES))
    else:
        body, spans = _render([_person(rng, fake, shape)], [], mode)
    ctx = rng.choice((pools or CONTEXTS)[shape])
    head = ctx.index("{n}")
    return ctx.replace("{n}", body), [(s + head, e + head, l) for s, e, l in spans], shape, ctx
