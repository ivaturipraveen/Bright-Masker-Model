"""The label groups GLiNER is called with come from data/ner_label_groups.yaml (path in config), not from entity ids typed into the code.
The golden file holds the exact groups the code produced before the move: the move must not change any request's labels or their order."""
import json
from pathlib import Path

import pytest
import yaml

from config import AppConfig, Config, DEFAULT_ENTITIES_CONFIG
from exceptions import ConfigValidationError
from pipeline.ner_layer import NerLayer

GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "ner_label_groups_golden.json").read_text(encoding="utf-8"))


def _groups(cfg):
    layer = NerLayer(cfg)
    layer._device = "cpu"
    layer._build_labels()
    return layer._label_groups


def test_default_profile_groups_are_exactly_the_golden_ones():
    assert _groups(AppConfig()) == GOLDEN["default_105"]


def test_nvidia_profile_groups_are_exactly_the_golden_ones():
    assert _groups(AppConfig(settings=Config(model_profile="nvidia"))) == GOLDEN["nvidia_141"]


def test_every_id_in_the_groups_file_is_a_real_entity_in_some_profile():
    ids = {e["id"] for e in yaml.safe_load(DEFAULT_ENTITIES_CONFIG.read_text(encoding="utf-8"))["entities"]}
    in_groups = [i for g in AppConfig().ner_label_groups for i in g]
    assert not [i for i in in_groups if i not in ids]
    assert len(in_groups) == len(set(in_groups))            # an entity sits in one group only


@pytest.mark.parametrize("body", ["groups: []", "groups: [[]]", "groups: [[a, a]]", "groups: [[a], [a]]", "groups: [[1]]", "nope: 1", "groups: [a]"])
def test_a_bad_groups_file_stops_startup(tmp_path, body):
    f = tmp_path / "g.yaml"
    f.write_text(body, encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        AppConfig(settings=Config(ner_label_groups_path=str(f)))


def test_a_missing_groups_file_stops_startup(tmp_path):
    with pytest.raises(ConfigValidationError):
        AppConfig(settings=Config(ner_label_groups_path=str(tmp_path / "none.yaml")))


def test_a_custom_groups_file_is_used(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text("groups:\n  - [person_name, email_address]\n  - [ssn]\n", encoding="utf-8")
    labels = _groups(AppConfig(settings=Config(ner_label_groups_path=str(f))))
    assert labels[0] == ["Person / Full Name / Alias", "Email Address"] or len(labels[0]) == 2
    assert len(labels[1]) == 1


def test_the_nvidia_profile_asks_all_labels_in_one_call_like_a_gpu():
    """Splitting the labels made this model guess: F1 0.74 with 8 groups against 0.87 with one call on the same 59 texts."""
    grouped, single = NerLayer(AppConfig(settings=Config(model_profile="nvidia"))), NerLayer(AppConfig(settings=Config(model_profile="nvidia", ner_single_call=True)))
    for layer in (grouped, single):
        layer._device = "cpu"
        layer._build_labels()
    assert len(grouped._label_groups) > 1
    assert single._label_groups == [grouped._flat_labels] and single._flat_labels == grouped._flat_labels      # same labels, same order as on a GPU


@pytest.mark.parametrize("profile, single", [("nvidia", True), ("urchade", False)])
def test_each_profile_says_how_its_model_is_asked(profile, single, tmp_path):
    import model_profile
    settings = model_profile.activate({"MODEL_PROFILE": profile, "NVIDIA_MODEL_PATH": str(tmp_path)}).settings
    assert settings.ner_single_call is single
