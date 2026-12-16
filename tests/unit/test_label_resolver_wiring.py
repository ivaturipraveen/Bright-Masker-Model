"""BM-185 wiring: the NER layer scores windows for the resolver, the pipeline calls the resolver after the merge, the model profiles carry each
model's look-alike map, and both shipped data files agree with their model's entity list. No GLiNER is loaded."""
import asyncio
import json
from pathlib import Path

import pytest

import model_profile as mp
import second_model
from config import AppConfig, Config
from exceptions import ConfigValidationError, LayerFailureError
from models.schemas import DetectedSpan
from pipeline.label_resolver import LabelResolver, load_candidates, maybe_resolver
from pipeline.ner_layer import NerLayer
from tests.support import StubLayer, make_pipeline

REPO = Path(mp.__file__).resolve().parent
CITY, COURT = "city_name", "court_name"


class FakeModel:
    def __init__(self, ents=None, boom=False):
        self.ents, self.boom, self.calls = ents or [], boom, []

    def batch_predict_entities(self, texts, labels, threshold=0.5, **kw):
        self.calls.append((list(texts), list(labels), threshold))
        if self.boom:
            raise RuntimeError("model exploded")
        return [list(self.ents) for _ in texts]


def _layer(model):
    layer = NerLayer(AppConfig())
    layer._model = model
    return layer


# ── NerLayer.score_windows ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_score_windows_asks_the_loaded_model_with_the_floor_score():
    m = FakeModel([{"start": 0, "end": 3, "label": "x", "score": 0.4}])
    out = asyncio.run(_layer(m).score_windows(["abc", "def"], ["x", "y"]))
    assert out == [m.ents, m.ents]
    assert m.calls == [(["abc", "def"], ["x", "y"], AppConfig().label_resolver_min_score)]


def test_score_windows_fails_loudly_when_the_model_errors_or_is_missing():
    with pytest.raises(LayerFailureError):
        asyncio.run(_layer(FakeModel(boom=True)).score_windows(["a"], ["x"]))
    with pytest.raises(LayerFailureError):
        asyncio.run(_layer(None).score_windows(["a"], ["x"]))


# ── pipeline ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

TEXT = "Hearing at Springfield Court tomorrow"


class OneSpan(StubLayer):
    def __init__(self, cfg, value, entity_id):
        super().__init__()
        s = TEXT.index(value)
        self.span = DetectedSpan(text=value, start=s, end=s + len(value), entity_id=entity_id, display_name=cfg.entities_by_id[entity_id].display_name,
                                 confidence=1.0, source="pattern", detector="regex")

    async def analyze(self, *a):
        return [self.span]


def _resolver_cfg(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"schema": 1, "candidates": {CITY: [COURT]}}))
    return AppConfig(settings=Config(label_resolver_enabled="1", label_resolver_candidates_path=str(p)))


async def _court_wins(windows, labels):
    cfg = AppConfig()
    return [[{"start": 0, "end": len(w), "label": cfg.entities_by_id[COURT].gliner_label, "score": 0.9}] for w in windows]


def _pipe(cfg, scorer):
    p = make_pipeline(OneSpan(cfg, "Springfield", CITY), StubLayer(), cfg)
    p.label_resolver = LabelResolver(cfg, scorer) if scorer else None
    return p


def test_pipeline_masks_with_the_resolved_label(tmp_path):
    cfg = _resolver_cfg(tmp_path)
    out = asyncio.run(_pipe(cfg, _court_wins).process(TEXT))
    assert [s.entity_id for s in out.detected_spans] == [COURT]
    assert "Springfield" not in out.masked_text and out.masked_text.count("{COURT:") == 1


def test_pipeline_without_the_resolver_is_unchanged(tmp_path):
    cfg = _resolver_cfg(tmp_path)
    out = asyncio.run(_pipe(cfg, None).process(TEXT))
    assert [s.entity_id for s in out.detected_spans] == [CITY]


def test_a_failing_resolver_still_masks_with_the_original_label(tmp_path):
    cfg = _resolver_cfg(tmp_path)

    async def boom(windows, labels):
        raise RuntimeError("gpu")

    out = asyncio.run(_pipe(cfg, boom).process(TEXT))
    assert [s.entity_id for s in out.detected_spans] == [CITY] and "Springfield" not in out.masked_text


def test_the_resolver_respects_the_callers_entity_selection(tmp_path):
    cfg = _resolver_cfg(tmp_path)
    out = asyncio.run(_pipe(cfg, _court_wins).process(TEXT, entity_ids={CITY}))
    assert [s.entity_id for s in out.detected_spans] == [CITY]


def test_maybe_resolver_is_none_when_off_and_built_when_on(tmp_path):
    assert maybe_resolver(AppConfig(settings=Config(label_resolver_enabled="0")), _court_wins) is None
    assert isinstance(maybe_resolver(_resolver_cfg(tmp_path), _court_wins), LabelResolver)


# ── per-model data files and profile wiring ──────────────────────────────────────────────────────────────────────────────────────────────

def test_each_shipped_candidate_file_matches_its_models_entity_list(tmp_path):
    for name in ("urchade", "nvidia"):
        env = {"MODEL_PROFILE": name}
        if name == "nvidia":
            w = tmp_path / "w"; w.mkdir(exist_ok=True); env["NVIDIA_MODEL_PATH"] = str(w)
        active = mp.activate(env, tmp_path)
        assert load_candidates(active.settings.label_resolver_candidates_path, AppConfig(settings=active.settings))     # validates every id


def test_the_urchade_map_is_not_valid_for_the_nvidia_entity_list_when_it_names_added_entities(tmp_path):
    w = tmp_path / "w"; w.mkdir()
    active = mp.activate({"MODEL_PROFILE": "nvidia", "NVIDIA_MODEL_PATH": str(w)}, tmp_path)
    assert active.settings.label_resolver_candidates_path.endswith("nvidia.json")
    assert mp.activate({}, tmp_path).settings.label_resolver_candidates_path.endswith("urchade.json")


def test_an_explicit_environment_path_beats_the_profile(tmp_path):
    p = tmp_path / "mine.json"
    assert mp.activate({"LABEL_RESOLVER_CANDIDATES_PATH": str(p)}, tmp_path).settings.label_resolver_candidates_path == str(p)


def test_the_second_model_gets_its_own_candidate_file(tmp_path):
    w = tmp_path / "w"; w.mkdir()
    s = second_model.SecondModelSettings.from_env({"SECOND_MODEL_PATH": str(w), "SECOND_MODEL_THRESHOLD": "0.3"})
    assert s.label_candidates_path.name == "nvidia.json"
    with second_model.new_work_dir() as d:
        sm = second_model.build_second_model(s, Config().entities_config_path, Path(d))
        assert sm.config.label_resolver_candidates_path.endswith("nvidia.json")
