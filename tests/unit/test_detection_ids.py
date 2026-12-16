"""BM-191 step 1: which entities the detectors must run for when a request selects some. A selected entity can be produced by ANOTHER entity's
detector (a fallback relabel, the order-id relabel), so the run set is the selection plus those helpers. Data-driven: no entity id lives in code."""
import re
from pathlib import Path

import pytest
import yaml

from config import AppConfig, Config
from exceptions import ConfigValidationError
from models.schemas import DetectedSpan
from pipeline.orchestrator import _relabel_order_ids

CFG = AppConfig()


def test_no_selection_means_run_everything():
    assert CFG.detection_ids(None) is None


def test_a_selection_without_helpers_is_unchanged():
    assert CFG.detection_ids(frozenset({"email_address"})) == frozenset({"email_address"})


def test_a_fallback_source_is_added_for_its_target():
    sources = {e.id for e in CFG.entities if e.fallback_entity == "person_name"}
    assert sources                                                     # the yaml has at least one (card_holder_name)
    assert CFG.detection_ids(frozenset({"person_name"})) == frozenset({"person_name"}) | sources


def test_the_order_id_relabel_source_comes_from_the_yaml():
    ref = CFG.entities_by_id["booking_reference"]
    assert ref.relabel_from and set(ref.relabel_from) <= set(CFG.entities_by_id)
    assert set(ref.relabel_from) <= CFG.detection_ids(frozenset({"booking_reference"}))


def test_the_result_is_a_frozenset_and_does_not_mutate_the_input():
    sel = frozenset({"person_name"})
    out = CFG.detection_ids(sel)
    assert isinstance(out, frozenset) and sel == frozenset({"person_name"})


def _yaml_with(tmp_path, edit):
    doc = yaml.safe_load(Config().entities_config_path.read_text(encoding="utf-8"))
    edit({e["id"]: e for e in doc["entities"]})
    p = tmp_path / "e.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=10_000), encoding="utf-8")
    return p


def test_an_unknown_relabel_from_id_stops_startup(tmp_path):
    p = _yaml_with(tmp_path, lambda by: by["booking_reference"].update(relabel_from=["no_such_entity"]))
    with pytest.raises(ConfigValidationError, match="no_such_entity"):
        AppConfig(settings=Config(entities_config_path=str(p)))


def test_the_order_id_relabel_reads_relabel_from_not_a_hardcoded_id(tmp_path):
    text = "Order ID 4111 1111 1111 1111"
    start = text.index("4111")
    mk = lambda cfg: DetectedSpan(text=text[start:], start=start, end=len(text), entity_id="credit_card_number",
                                 display_name=cfg.entities_by_id["credit_card_number"].display_name, confidence=1.0, source="pattern")
    assert _relabel_order_ids(text, [mk(CFG)], CFG)[0].entity_id == "booking_reference"
    p = _yaml_with(tmp_path, lambda by: by["booking_reference"].pop("relabel_from", None))
    bare = AppConfig(settings=Config(entities_config_path=str(p)))
    assert _relabel_order_ids(text, [mk(bare)], bare)[0].entity_id == "credit_card_number"       # no relabel_from: no relabel
