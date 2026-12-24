"""P4: a value matched by the same generic regex for ~31 entities carries no label evidence. A keyword near the value
(`vote_context` in the yaml) is independent evidence for the entity it names: +1 support, so that entity wins."""
import os
import sys

import pytest

from config import AppConfig
from models.schemas import DetectedSpan
from pipeline.span_merger import SpanMerger

CFG = AppConfig()
E = CFG.entities_by_id
M = SpanMerger()


def sp(value, text, entity, detector="regex", source="pattern", ml=None):
    s = text.index(value)
    return DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity, display_name=entity, confidence=1.0,
                        source=source, match_length=ml or len(value), detector=detector)


def winner(text, value, entities, cfgs=E):
    out = SpanMerger().merge_all([sp(value, text, e) for e in entities], cfgs, text)
    return [s.entity_id for s in out]


def without_votes(cfgs):
    return {k: v.model_copy(update={"vote_context": []}) for k, v in cfgs.items()}


SHARED = ["stolen_boats", "arrest_record", "claim_number", "parole_record", "wanted_person_report"]


def test_yaml_declares_vote_words_for_the_entities_that_share_the_generic_id_pattern():
    for ent in ("claim_number", "parole_record", "stolen_boats", "arrest_record", "student_id", "employee_id",
                "wanted_person_report", "incarceration_info", "insurance_policy_number"):
        assert E[ent].vote_context, ent


@pytest.mark.parametrize("text,value,expected", [
    ("Please quote claim number CLM-882901 on the call.", "CLM-882901", "claim_number"),
    ("The parole officer filed PAR-48213 yesterday.", "PAR-48213", "parole_record"),
    ("Report of a stolen boat SB-2026-00417 was made.", "SB-2026-00417", "stolen_boats"),
    ("Subject was arrested, record AR-994120 attached.", "AR-994120", "arrest_record"),
])
def test_a_keyword_near_the_value_picks_the_entity_it_names(text, value, expected):
    assert winner(text, value, SHARED) == [expected]


def test_the_vote_decides_regardless_of_input_order():
    t = "Please quote claim number CLM-882901 on the call."
    a = [sp("CLM-882901", t, e) for e in SHARED]
    assert [s.entity_id for s in SpanMerger().merge_all(list(reversed(a)), E, t)] == ["claim_number"]


def test_without_a_keyword_the_old_order_decides_exactly_as_before():
    t = "Reference BLN-558201 was attached."
    assert winner(t, "BLN-558201", SHARED) == winner(t, "BLN-558201", SHARED, without_votes(E))


def test_a_keyword_must_be_a_whole_word_and_near():
    t = "Reclaimed items list " + "x " * 40 + "CLM-882901 listed."          # 'claim' inside 'Reclaimed', and far away
    assert winner(t, "CLM-882901", SHARED) == winner(t, "CLM-882901", SHARED, without_votes(E))


def test_an_anchored_regex_still_beats_a_vote():
    t = "claim number CLM-882901 on file."
    anchored = sp("CLM-882901", t, "parole_record", ml=len("claim number CLM-882901"))
    others = [sp("CLM-882901", t, "claim_number")]
    out = SpanMerger().merge_all([anchored] + others, E, t)
    assert [s.entity_id for s in out] == ["parole_record"]


def test_two_entities_with_votes_tie_and_fall_back_to_the_old_order():
    t = "claim number and parole officer: CLM-882901 here."
    both = winner(t, "CLM-882901", ["claim_number", "parole_record"])
    assert len(both) == 1


def test_a_model_span_gets_the_same_vote():
    t = "Please quote claim number CLM-882901 on the call."
    spans = [sp("CLM-882901", t, "claim_number", "gliner", "ner"), sp("CLM-882901", t, "parole_record")]
    assert [s.entity_id for s in SpanMerger().merge_all(spans, E, t)] == ["claim_number"]


def test_a_vote_only_applies_to_identifier_shaped_values():
    t = "It appears on the rap sheet for Darius Cole today."
    spans = [sp("Darius Cole", t, "chri", "gliner", "ner"), sp("Darius Cole", t, "person_name", "gliner", "ner")]
    assert winner_names(spans, t) == winner_names(spans, t, without_votes(E))


def test_a_signed_off_name_is_not_a_signature_vote():
    t = "Thanks for your help.\n\nSigned,\nBianca Cohen"
    spans = [sp("Bianca Cohen", t, "signature", "gliner", "ner"), sp("Bianca Cohen", t, "person_name", "gliner", "ner")]
    assert winner_names(spans, t) == winner_names(spans, t, without_votes(E))


def winner_names(spans, t, cfgs=E):
    return [s.entity_id for s in SpanMerger().merge_all(spans, cfgs, t)]


@pytest.mark.parametrize("ent,word", [("signature", "signed"), ("signature", "signature"), ("claim_number", "claim"),
                                      ("tax_id_number", "tin"), ("tax_id_number", "ein"), ("terminal_id", "pos")])
def test_no_vote_word_is_a_bare_common_word(ent, word):
    assert word not in E[ent].vote_context
