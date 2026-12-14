"""BM-076: default file locations must not depend on the folder the program is started from."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import config  # noqa: E402
import main as cli  # noqa: E402


def test_default_entities_file_is_found_from_any_start_folder(tmp_path, monkeypatch):
    for var in ("ENTITIES_CONFIG_PATH", "NER_THRESHOLDS_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)                      # an empty folder: a "./entities_config.yaml" default cannot work here
    s = config.Config()
    assert s.entities_config_path.is_absolute() and s.entities_config_path.exists()
    assert s.entities_config_path == ROOT / "entities_config.yaml"


def test_default_thresholds_path_is_anchored_to_the_repo_not_the_start_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("NER_THRESHOLDS_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    assert Path(config.Config().ner_thresholds_path) == ROOT / "ner_thresholds.json"


def test_an_explicit_environment_path_still_wins(tmp_path, monkeypatch):
    f = tmp_path / "mine.yaml"
    monkeypatch.setenv("ENTITIES_CONFIG_PATH", str(f))
    assert config.Config().entities_config_path == f


def test_command_line_default_config_is_the_repo_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.DEFAULT_ENTITIES_CONFIG == ROOT / "entities_config.yaml" and cli.DEFAULT_ENTITIES_CONFIG.exists()


def test_base_model_name_comes_from_the_environment_with_the_old_default(monkeypatch):
    monkeypatch.delenv("GLINER_MODEL_NAME", raising=False)
    assert config.Config().gliner_model_name == "urchade/gliner_large-v2.1"
    monkeypatch.setenv("GLINER_MODEL_NAME", "nvidia/gliner-PII")
    assert config.Config().gliner_model_name == "nvidia/gliner-PII"
