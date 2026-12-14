"""Evidence-tier merge, step 2 (BM-036): a winner that is only a fragment of a displaced loser's extent is widened to it
(clipped so it never touches a neighbouring kept span), so no part of the value is left unmasked.
Draft outside the repo until the live gate ends; move to Bright-Masker-Model/tests/test_cluster_union.py."""
import os
import random
import sys
import time

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
E = CFG.entities_by_id
M = SpanMerger()


def sp(start, end, entity_id, det, text, conf=0.99, ml=None):
    src = "pattern" if det == "regex" else "ner"
    return DetectedSpan(text=text[start:end], start=start, end=end, entity_id=entity_id, display_name=entity_id,
                        confidence=conf, source=src, match_length=ml or (end - start), detector=det)


def out(spans, text):
    return sorted((s.start, s.end, s.entity_id) for s in M.merge_all(spans, E, text))


def test_a_fragment_winner_is_widened_to_the_value_that_contains_it():
    t = "Ref TXN-ABN-7741 ok"
    spans = [sp(8, 16, "transaction_id", "regex", t), sp(8, 16, "transaction_id", "gliner", t),
             sp(4, 16, "state_id_number", "gliner", t)]
    assert out(spans, t) == [(4, 16, "transaction_id")]            # whole TXN-ABN-7741, label of the winner


def test_a_partially_overlapping_loser_does_not_widen_the_winner():
    t = "Call 555-123-4567 today"
    spans = [sp(5, 17, "phone_number", "regex", t), sp(5, 17, "phone_number", "gliner", t),
             sp(10, 22, "bank_account_number", "gliner", t)]       # sticks out to the right, does not contain the winner
    assert out(spans, t) == [(5, 17, "phone_number")]


def test_widening_stops_at_a_neighbouring_kept_span():
    t = "Card number: 4487855041412330  Exp: 04/30"
    card = [sp(13, 29, "credit_card_number", "regex", t), sp(13, 29, "credit_card_number", "presidio", t)]
    expiry = [sp(36, 41, "card_expiration_date", "regex", t, ml=11)]
    wide = [sp(13, 41, "bank_account_number", "gliner", t)]        # swallows both values
    res = out(card + expiry + wide, t)
    ids = {e for _, _, e in res}
    assert "card_expiration_date" in ids and "credit_card_number" in ids          # neither value is lost
    spans = sorted(res)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))                    # never overlapping
    assert [s for s in spans if s[2] == "credit_card_number"][0][1] <= 36         # clipped before the expiry


def test_no_text_means_no_widening():
    spans = [sp(8, 16, "transaction_id", "regex", "x" * 30), sp(8, 16, "transaction_id", "gliner", "x" * 30),
             sp(4, 16, "state_id_number", "gliner", "x" * 30)]
    assert sorted((s.start, s.end) for s in M._resolve_overlaps(M._remove_exact_duplicates(spans), E)) == [(8, 16)]


def test_output_is_consistent_with_the_text_and_never_overlaps():
    rng = random.Random(3)
    ents = ["transaction_id", "state_id_number", "phone_number", "person_name"]
    t = "".join(rng.choice("abc DEF 123-") for _ in range(120))
    for _ in range(80):
        spans = []
        for _ in range(rng.randint(0, 14)):
            a = rng.randint(0, 100)
            b = min(120, a + rng.randint(2, 20))
            spans.append(sp(a, b, rng.choice(ents), rng.choice(["regex", "presidio", "gliner"]), t, rng.random()))
        res = sorted(M.merge_all(spans, E, t), key=lambda s: s.start)
        assert all(0 <= s.start < s.end <= len(t) and s.text == t[s.start:s.end] for s in res)
        assert all(a.end <= b.start for a, b in zip(res, res[1:]))


def test_widening_never_masks_less_than_without_it(monkeypatch):
    rng = random.Random(11)
    ents = ["transaction_id", "state_id_number", "phone_number", "person_name"]
    t = "".join(rng.choice("abc DEF 123-") for _ in range(120))
    for _ in range(60):
        spans = []
        for _ in range(rng.randint(1, 14)):
            a = rng.randint(0, 100)
            spans.append(sp(a, min(120, a + rng.randint(2, 20)), rng.choice(ents),
                            rng.choice(["regex", "presidio", "gliner"]), t, rng.random()))
        with_union = {i for s in M.merge_all(spans, E, t) for i in range(s.start, s.end)}
        monkeypatch.setattr(SpanMerger, "_widen_to_displaced", lambda self, result, displaced, text: result)
        without = {i for s in M.merge_all(spans, E, t) for i in range(s.start, s.end)}
        monkeypatch.undo()
        assert without <= with_union


def test_merge_is_idempotent_and_order_independent():
    t = "Ref TXN-ABN-7741 ok"
    spans = [sp(8, 16, "transaction_id", "regex", t), sp(8, 16, "transaction_id", "gliner", t),
             sp(4, 16, "state_id_number", "gliner", t)]
    once = M.merge_all(spans, E, t)
    pub = lambda spans: [(x.start, x.end, x.entity_id, x.text) for x in spans]   # `support` is internal
    assert pub(M.merge_all(once, E, t)) == pub(once)
    assert out(list(reversed(spans)), t) == out(spans, t)


def test_large_input_stays_linear():
    n = 5000
    t = "Anna Berg " * n
    spans = [sp(i * 10, i * 10 + 9, "person_name", "gliner", t, 0.95) for i in range(n)]
    t0 = time.perf_counter()
    assert len(M.merge_all(spans, E, t)) == n and time.perf_counter() - t0 < 5.0


def test_real_case_nem_054_a_displaced_wide_span_must_not_leave_the_value_unmasked():
    """validation_v1 row nem-054 (a /verify gate FAILED on it): the wide model span beat three candidates on
    'Hartford Mutual Insurance', then lost to the short regex span 'Statement', and nothing covered the name."""
    t = "Hartford Mutual Insurance\n\nPolicy Statement\n\nThis"
    spans = [sp(0, 25, "organization_name", "presidio", t, 0.85), sp(0, 25, "insurance_company_name", "regex", t, 1.0),
             sp(0, 25, "claim_number", "gliner", t, 1.0), sp(0, 43 - 2, "insurance_policy_number", "gliner", t, 1.0),
             sp(27, 41, "insurance_policy_number", "regex", t, 1.0)]
    covered = {i for s in M.merge_all(spans, E, t) for i in range(s.start, s.end)}
    assert set(range(0, 25)) <= covered
