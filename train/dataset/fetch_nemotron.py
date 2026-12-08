"""Download the Nemotron-PII *train* split (public, CC BY 4.0, NVIDIA) to train/data/raw/ (git-ignored).
The 391-row test set uses the *test* split; the two splits share no uid or text (checked 2026-12-07).
    python train/dataset/fetch_nemotron.py
Needs network. Prints the SHA-256 so a run can record it; the builder also records it in manifest.json."""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/nvidia/Nemotron-PII/resolve/main/data/train-00000-of-00001.parquet"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "nemotron_train.parquet"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"already present: {OUT}")
    else:
        tmp = OUT.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(OUT)
    print(f"{OUT}  sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
