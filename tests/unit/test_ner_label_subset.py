"""With NER_LABEL_SUBSET on, GLiNER gets only the labels of the entities a request needs. Off (NER_LABEL_SUBSET=0) or no selection: exactly the full
label groups. Per-request label lists are arguments, never shared state. A fake model records what it is asked; no GLiNER is loaded."""
import asyncio

import pytest

from config import AppConfig, Config
from exceptions import LayerFailureError
from pipeline.ner_layer import NerLayer

FULL = AppConfig(settings=Config(ner_label_subset="0"))   # the switch off: every label, whatever the request selects
ON = AppConfig(settings=Config(ner_label_subset="1"))


class Recorder:
    def __init__(self, boom=False, delay=0.0):
        self.calls, self.boom, self.delay = [], boom, delay

    def predict_entities(self, text, labels, threshold=0.5, **kw):
        import time
        if self.delay:
            time.sleep(self.delay)
        if self.boom:
            raise RuntimeError("model exploded")
        self.calls.append(tuple(labels))
        return []


def _layer(cfg, model):
    layer = NerLayer(cfg)
    layer._model, layer._device = model, "cpu"
    layer._build_labels()
    return layer


def _labels(cfg, ids):
    return {cfg.entities_by_id[i].gliner_label for i in ids}


def test_on_by_default():
    assert Config().ner_label_subset is True
    assert AppConfig().ner_label_subset is True


def test_flag_off_or_no_selection_keeps_todays_groups():
    for cfg, ids in ((FULL, frozenset({"email_address"})), (ON, None)):
        layer = _layer(cfg, Recorder())
        groups, flat = layer._labels_for(ids)
        assert groups is layer._label_groups and flat is layer._flat_labels


def test_flag_on_passes_only_the_selected_labels_in_group_order_without_empty_groups():
    layer = _layer(ON, Recorder())
    ids = frozenset(list(ON.entities_by_id)[:7])
    groups, flat = layer._labels_for(ids)
    assert set(flat) == _labels(ON, ids) and all(groups) and [l for g in groups for l in g] == flat
    order = {l: i for i, l in enumerate(layer._flat_labels)}
    assert flat == sorted(flat, key=order.get)                                        # deterministic: group order, then yaml order


def test_the_model_is_asked_only_for_those_labels():
    rec = Recorder()
    layer = _layer(ON, rec)
    ids = frozenset({"email_address", "credit_card_number"})
    asyncio.run(layer.analyze("hello world", ids))
    assert rec.calls and {l for c in rec.calls for l in c} == _labels(ON, ids)


def test_an_empty_label_set_makes_no_model_call():
    rec = Recorder()
    layer = _layer(ON, rec)
    no_label = [i for i, e in ON.entities_by_id.items() if not e.gliner_label][:1] or ["__none__"]
    assert asyncio.run(layer.analyze("x", frozenset(no_label))) == [] and rec.calls == []


def test_a_model_error_under_a_subset_still_fails_the_request():
    layer = _layer(ON, Recorder(boom=True))
    with pytest.raises(LayerFailureError):
        asyncio.run(layer.analyze("hello", frozenset({"email_address"})))


def test_concurrent_requests_each_see_only_their_own_labels():
    rec = Recorder(delay=0.002)
    layer = _layer(ON, rec)
    ids = list(ON.entities_by_id)
    subsets = [frozenset(ids[i:i + 3]) for i in range(0, 60, 3)]

    async def run():
        return await asyncio.gather(*[layer.analyze("hello", s) for s in subsets])

    asyncio.run(run())
    allowed = [_labels(ON, s) for s in subsets]
    assert all(any(set(c) <= a for a in allowed) for c in rec.calls)                  # no call mixes labels from two requests...
    assert {l for c in rec.calls for l in c} == set().union(*allowed) - set()        # ...and every request's labels were asked
    assert layer._label_groups == _layer(ON, Recorder())._label_groups               # shared state untouched


def test_an_on_request_only_label_is_asked_only_when_the_request_names_it():
    """A name is one person OR a first and a last name. Asked together, the labels compete for the same words; so the parts are asked on request."""
    cfg = AppConfig(settings=Config(ner_label_subset="1", model_profile="urchade"))
    assert cfg.detection_ids(None) is None                                            # nothing marked: no selection still means everything
    part = cfg.entities_by_id["email_address"]
    part.on_request_only = ["urchade"]
    asked = cfg.detection_ids(None)
    assert asked == frozenset(cfg.entities_by_id) - {"email_address"}
    rec = Recorder()
    asyncio.run(_layer(cfg, rec).analyze("hello world", asked))
    labels = {l for c in rec.calls for l in c}
    assert part.gliner_label not in labels and cfg.entities_by_id["person_name"].gliner_label in labels
    assert "email_address" in cfg.detection_ids(frozenset({"email_address"}))
