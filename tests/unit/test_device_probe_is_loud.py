"""when the GPU probe itself fails, the layer fell back to CPU with no log, so a slow service on a GPU machine had no visible cause.
Now the fallback is logged as a warning that names the error."""
import pytest
import torch
from structlog.testing import capture_logs

from pipeline.ner_layer import _best_device


def test_a_failing_probe_falls_back_to_cpu_and_says_so(monkeypatch):
    monkeypatch.delenv("GLINER_DEVICE", raising=False)

    def broken():
        raise RuntimeError("driver exploded")
    monkeypatch.setattr(torch.cuda, "is_available", broken)
    with capture_logs() as logs:
        assert _best_device() == "cpu"
    warn = [l for l in logs if l["event"] == "device_probe_failed"]
    assert warn and warn[0]["log_level"] == "warning" and "driver exploded" in warn[0]["error"]


def test_a_forced_device_is_used_without_probing(monkeypatch):
    monkeypatch.setenv("GLINER_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("must not probe when forced"))
    assert _best_device() == "cpu"
