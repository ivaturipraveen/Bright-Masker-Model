"""run.sh with stand-ins for pip, aws and uvicorn: which weights it downloads, and that the environment wins over .env."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = {"FINE_TUNED_MODEL_PATH": "models/pii_gliner", "S3_MODEL_PREFIX": "models/pii_gliner", "GLINER_THRESHOLD": "0.35"}


@pytest.fixture
def run(tmp_path):
    for name in ("run.sh", "requirements.txt", "model_profiles.yaml", "entities_config.yaml", *(p.name for p in ROOT.glob("*.py"))):
        shutil.copy(ROOT / name, tmp_path)
    for folder in ("models/__init__.py", "models/schemas.py"):
        (tmp_path / "models").mkdir(exist_ok=True)
        shutil.copy(ROOT / folder, tmp_path / folder)
    for folder in ("pipeline", "utils", "strategies"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__"))
    tools = tmp_path / ".venv" / "bin"
    tools.mkdir(parents=True)
    aws = 'echo "aws key=$AWS_ACCESS_KEY_ID $*"; [ -n "${EMPTY_BUCKET:-}" ] || touch "$4/pytorch_model.bin"'
    for name, body in {"python": f'exec "{sys.executable}" "$@"', "pip": ":", "aws": aws, "uvicorn": 'echo "uvicorn $*"'}.items():
        (tools / name).write_text(f"#!/bin/bash\n{body}\n")
        (tools / name).chmod(0o755)

    def go(dotenv="", **env):
        (tmp_path / ".env").write_text(dotenv)
        return subprocess.run(["bash", "run.sh"], cwd=tmp_path, env={"PATH": os.environ["PATH"], **env}, capture_output=True, text=True, timeout=90)
    return go


def test_the_switch_picks_the_weights_with_the_settings_production_has_today(run):
    nvidia = run(AWS_ACCESS_KEY_ID="from-pod", MODEL_MODE="nvidia", UVICORN_RELOAD="0", **PRODUCTION)
    urchade = run("AWS_ACCESS_KEY_ID=from-file\nMODEL_MODE=nvidia\n", MODEL_MODE="urchade", **PRODUCTION)
    assert "aws key=from-pod s3 sync s3://brightmasker/models/pii_gliner_nvidia/ models/pii_gliner_nvidia/" in nvidia.stdout, nvidia.stderr
    assert "aws key=from-file s3 sync s3://brightmasker/models/pii_gliner/ models/pii_gliner/" in urchade.stdout, urchade.stderr
    assert "uvicorn app:app" in nvidia.stdout and "uvicorn app:app" in urchade.stdout


def test_a_wrong_switch_or_an_empty_bucket_stops_the_start(run):
    wrong, empty = run(MODEL_MODE="nvidai"), run(EMPTY_BUCKET="1")
    assert wrong.returncode and "nvidai" in wrong.stderr and empty.returncode and "no weights at s3://" in empty.stderr
    assert "uvicorn" not in wrong.stdout + empty.stdout
