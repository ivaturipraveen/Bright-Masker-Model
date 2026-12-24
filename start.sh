#!/usr/bin/env bash
# GPU training entry point (RunPod / any Linux CUDA box) for the CURRENT model recipe.
# Trains on a dataset folder made by train/generate_data.py, with train/configs/finetune.yaml (the base model is set there), then picks
# the best epoch by dev F1. Make the dataset first: that step needs the sealed test set, which stays off the GPU machine.
#
# Usage:
#   ./start.sh --data train/data/<dataset> --out models/fine_tuned/<new folder>
#   ./start.sh --data ... --out ... --hardware gpu24                # hardware preset from the settings (a100 | gpu24 | cpu_smoke)
#   ./start.sh --data ... --out ... --base-model <checkpoint>       # continue from another checkpoint (experiment run)
#
# Never writes .env and never touches the serving model folder: --out must be a NEW folder.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
FINETUNE_RECIPE="$ROOT/train/configs/finetune.yaml"
HARDWARE="a100"
OUT_DIR=""
DATA_DIR=""
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)        OUT_DIR="$2"; shift 2 ;;
    --hardware)   HARDWARE="$2"; shift 2 ;;
    --base-model) EXTRA+=(--base-model "$2"); shift 2 ;;
    --data)       DATA_DIR="$2"; shift 2 ;;
    -h|--help)    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown arg: $1 (see --help)" >&2; exit 1 ;;
  esac
done

[[ -n "$OUT_DIR" ]] || { echo "ERROR: --out <new model folder> is required" >&2; exit 1; }
[[ -f "$DATA_DIR/train_gliner.json" ]] || { echo "ERROR: --data <dataset folder> is required and must hold train_gliner.json" >&2; exit 1; }
[[ -e "$OUT_DIR" ]] && { echo "ERROR: $OUT_DIR already exists; training never overwrites a model" >&2; exit 1; }

if [[ ! -x "$PYTHON" ]]; then
  python3 -m venv --system-site-packages "$ROOT/.venv"     # keeps the pod's CUDA torch
  PYTHON="$ROOT/.venv/bin/python"
fi
"$PYTHON" -m pip install -q -r "$ROOT/train/requirements-train.txt"

echo "[1/2] Fine-tuning (recipe $FINETUNE_RECIPE, hardware $HARDWARE) -> $OUT_DIR"
"$PYTHON" "$ROOT/train/finetune.py" --recipe "$FINETUNE_RECIPE" --hardware "$HARDWARE" \
  --data "$DATA_DIR/train_gliner.json" --dev-data "$DATA_DIR/dev_gliner.json" --out "$OUT_DIR" "${EXTRA[@]}"

echo "[2/2] Choosing the best epoch by dev F1"
"$PYTHON" "$ROOT/train/select_checkpoint.py" --run "$OUT_DIR" --dev "$DATA_DIR/dev_gliner.json"
