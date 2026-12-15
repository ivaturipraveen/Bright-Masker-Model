"""Phase 1R: never silent, never raw text in logs (BM-161, BM-170, invalid regex)."""
import asyncio
from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from config import AppConfig, Config
from exceptions import ConfigValidationError, LayerFailureError
from pipeline.pattern_layer import PatternLayer
from tests.support import StubLayer, make_pipeline


def test_request_log_does_not_print_the_input_text(capsys):
    """BM-161: the first 60 characters of every request used to be printed to stderr."""
    secret = "Mrs Agnieszka Wisniewska-Brzeczyszczykiewicz lives at 9 Quince Row"
    pipe = make_pipeline(StubLayer(), StubLayer())
    asyncio.run(pipe.process(secret))
    err = capsys.readouterr().err
    assert "PII MASKING REQUEST" in err and "req_id" in err and "chars" in err      # the header is still there
    assert "Agnieszka" not in err and "Quince" not in err and "preview" not in err


def _layer_with_failing_presidio(monkeypatch):
    class Boom:
        registry = SimpleNamespace(recognizers=[])

        def analyze(self, **kw):
            raise RuntimeError("spacy exploded")
    monkeypatch.setattr(PatternLayer, "_build_analyzer", lambda self: Boom())
    return PatternLayer(AppConfig())


def test_presidio_exception_is_a_layer_failure_not_an_empty_result(monkeypatch):
    """BM-170: a Presidio error used to be a WARNING and an empty list: names Presidio would have found stayed unmasked."""
    layer = _layer_with_failing_presidio(monkeypatch)
    with pytest.raises(LayerFailureError):
        layer._run_presidio("John Smith lives here", "en")


def test_presidio_exception_gives_a_failed_request(monkeypatch):
    layer = _layer_with_failing_presidio(monkeypatch)
    pipe = make_pipeline(layer, StubLayer())
    with pytest.raises(LayerFailureError):
        asyncio.run(pipe.process("John Smith lives here"))


def test_presidio_failure_is_counted_and_logged_as_error(monkeypatch):
    layer = _layer_with_failing_presidio(monkeypatch)
    before = PatternLayer.presidio_errors_total
    with capture_logs() as logs, pytest.raises(LayerFailureError):
        layer._run_presidio("John Smith lives here", "en")
    assert PatternLayer.presidio_errors_total == before + 1
    assert [(l["event"], l["log_level"]) for l in logs] == [("presidio_analysis_failed", "error")]


def test_invalid_regex_in_yaml_stops_the_start(tmp_path):
    """An invalid pattern used to be a log line on every request and a pattern that never matched."""
    doc = tmp_path / "entities.yaml"
    doc.write_text("global: {}\nentities:\n- id: bad\n  display_name: Bad\n  patterns:\n  - '(unclosed'\n"
                   "  masking: {strategy: redact, format: '[BAD {n}]'}\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="invalid regex"):
        AppConfig(settings=Config(entities_config_path=doc))


# ---- slow-pattern observability (reporting only; nothing is skipped) -------------------------------------------------
def _plain_layer(**settings):
    PatternLayer._build_analyzer = lambda self: None
    return PatternLayer(AppConfig(settings=Config(**settings)))


def test_request_stats_list_the_slowest_patterns():
    pipe = make_pipeline(_plain_layer(), StubLayer())
    out = asyncio.run(pipe.process("Contact jane.doe@example.com or call 555-010-0100 today."))
    top = out.stats.pattern_ms_top
    assert 1 <= len(top) <= 5 and all({"entity_id", "pattern_index", "ms"} <= set(t) for t in top)
    assert [t["ms"] for t in top] == sorted((t["ms"] for t in top), reverse=True)


def test_a_slow_pattern_logs_a_warning_and_is_counted_but_still_runs():
    layer = _plain_layer(pattern_slow_warn_ms=0)         # every pattern is "slow" at a 0 ms threshold
    before = PatternLayer.slow_pattern_total
    with capture_logs() as logs:
        spans = layer._run_custom_patterns("Write to jane.doe@example.com today")
    assert any(s.entity_id == "email_address" for s in spans)           # reporting never changes the result
    assert PatternLayer.slow_pattern_total > before
    slow = [l for l in logs if l["event"] == "slow_pattern"]
    assert slow and all(l["log_level"] == "warning" and {"entity_id", "pattern_index", "ms"} <= set(l) for l in slow)


def test_no_warning_below_the_threshold():
    layer = _plain_layer(pattern_slow_warn_ms=60_000)
    before = PatternLayer.slow_pattern_total
    with capture_logs() as logs:
        layer._run_custom_patterns("Write to jane.doe@example.com today")
    assert PatternLayer.slow_pattern_total == before and not [l for l in logs if l["event"] == "slow_pattern"]


def test_health_reports_the_counters(monkeypatch):
    import app as app_mod
    monkeypatch.setattr(app_mod, "_app_config", AppConfig())
    body = asyncio.run(app_mod.health())
    assert "presidio_errors_total" in body and "slow_pattern_total" in body


def test_presidio_runs_only_the_recognizers_of_mapped_types(monkeypatch):
    """BM-183: all recognizers ran (UrlRecognizer: 47 s on 20K of `a.a.`) and their unmapped results were thrown away."""
    seen = {}

    class Spy:
        registry = SimpleNamespace(recognizers=[])

        def analyze(self, **kw):
            seen.update(kw)
            return []
    monkeypatch.setattr(PatternLayer, "_build_analyzer", lambda self: Spy())
    cfg = AppConfig()
    PatternLayer(cfg)._run_presidio("x", "en")
    assert sorted(seen["entities"]) == sorted(cfg.presidio_entity_map)
