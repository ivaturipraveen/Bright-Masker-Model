"""What git would publish: no weights, data sets, run outputs or secrets, and no address of a running service."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout")


@pytest.mark.parametrize("path", [
    ".env", "server.key", "models/pii_gliner/config.json", "models/pii_gliner_nvidia/tokenizer.json", "models/fine_tuned/x/tokenizer.json", "x/model.safetensors",
    "train/data/train_v1/train.jsonl", "data/validation/validation.jsonl", "runs/a", "wandb/a", "mlruns/a", "outputs/a", "multirun/a", "server.log"])
def test_private_and_heavy_files_are_ignored(path):
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0


def test_no_published_file_is_heavy_or_names_a_running_pod():
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    paths = [ROOT / f for f in files if f and (ROOT / f).is_file()]
    host = b".proxy." + b"runpod.net"
    assert [p.name for p in paths if p.stat().st_size > 1_000_000 or host in p.read_bytes()] == []
