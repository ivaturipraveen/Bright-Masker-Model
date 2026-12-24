#!/usr/bin/env bash
set -euo pipefail

# Read a single value from .env without sourcing it (avoids () issues in values).
_env_val() {
  grep -E "^${1}=" .env 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '\r' | sed 's/^["'\'']//; s/["'\'']$//' || true      # a missing key or file is an empty value, not an error
}

VENV=".venv"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
if [ -f .env ]; then
  _p="$(_env_val PORT)"; [ -n "$_p" ] && PORT="$_p"
  _h="$(_env_val HOST)"; [ -n "$_h" ] && HOST="$_h"
fi

# ── 1. Virtual environment ────────────────────────────────────────────────────
if [ ! -d "$VENV" ]; then
  echo "Creating virtual environment..."
  python3 -m venv "$VENV"
fi

# ── 2. Dependencies (cached — only reinstall if requirements.txt changed) ─────
REQ_HASH_FILE="$VENV/.requirements_hash"
REQ_HASH=$(md5sum requirements.txt 2>/dev/null || md5 -q requirements.txt 2>/dev/null || echo "none")
if [ ! -f "$REQ_HASH_FILE" ] || [ "$(cat "$REQ_HASH_FILE")" != "$REQ_HASH" ]; then
  echo "Installing dependencies..."
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -r requirements.txt
  echo "$REQ_HASH" > "$REQ_HASH_FILE"
else
  echo "Dependencies up to date — skipping install."
fi

# ── 3. spaCy model ────────────────────────────────────────────────────────────
SPACY_MODEL="${SPACY_MODEL_NAME:-en_core_web_sm}"
if ! "$VENV/bin/python" -c "import spacy; spacy.load('$SPACY_MODEL')" 2>/dev/null; then
  echo "Downloading spaCy model: $SPACY_MODEL"
  "$VENV/bin/pip" install -q "https://github.com/explosion/spacy-models/releases/download/${SPACY_MODEL}-3.8.0/${SPACY_MODEL}-3.8.0-py3-none-any.whl"
fi

# ── 4. .env (optional — RunPod uses system env vars instead) ──────────────────
if [ ! -f ".env" ]; then
  echo "  No .env file — using system environment variables."
fi

# ── 5. S3 model weights ───────────────────────────────────────────────────────
# System env (RunPod env vars panel) takes priority over .env file
S3_BUCKET="${S3_BUCKET:-$(_env_val S3_BUCKET)}"
S3_BUCKET="${S3_BUCKET:-brightmasker}"
# Weights folder and S3 folder of the model chosen with MODEL_MODE (model_profiles.yaml); a wrong setting stops here
WEIGHTS="$("$VENV/bin/python" -c "
import os
from dotenv import load_dotenv
load_dotenv('.env')
from model_profile import weights_source
print('\n'.join(weights_source(os.environ)))")"
MODEL_DIR="$(echo "$WEIGHTS" | sed -n 1p)"
S3_MODEL_PREFIX="$(echo "$WEIGHTS" | sed -n 2p)"

MODEL_BIN="$MODEL_DIR/pytorch_model.bin"

if [ ! -f "$MODEL_BIN" ]; then
  echo ""
  echo "  Model weights not found at $MODEL_DIR — downloading from S3..."

  # Install awscli into venv if not present
  if ! "$VENV/bin/python" -c "import awscli" 2>/dev/null; then
    "$VENV/bin/pip" install -q awscli
  fi

  mkdir -p "$MODEL_DIR"

  # Use system env first (RunPod env vars), fall back to .env file
  AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY_ID:-$(_env_val AWS_ACCESS_KEY_ID)}" \
  AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY:-$(_env_val AWS_SECRET_ACCESS_KEY)}" \
  AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}" \
  "$VENV/bin/aws" s3 sync "s3://${S3_BUCKET}/${S3_MODEL_PREFIX}/" "$MODEL_DIR/" \
    --exclude "*" \
    --include "pytorch_model.bin" \
    --include "gliner_config.json" \
    --include "tokenizer.json" \
    --include "tokenizer_config.json" \
    --no-progress

  [ -f "$MODEL_BIN" ] || { echo "ERROR: no weights at s3://${S3_BUCKET}/${S3_MODEL_PREFIX}/" >&2; exit 1; }
  echo "  Model downloaded: $MODEL_DIR"
else
  echo "  Model weights found at $MODEL_DIR — skipping S3 download."
fi

# ── 6. NVIDIA GPU optimizations ───────────────────────────────────────────────
if command -v nvidia-smi &>/dev/null; then
  echo ""
  echo "  Applying NVIDIA optimizations..."

  nvidia-smi -pm 1 > /dev/null 2>&1 || true
  nvidia-smi --auto-boost-default=0 > /dev/null 2>&1 || true
  nvidia-smi -ac "$(nvidia-smi --query-gpu=clocks.max.memory,clocks.max.sm --format=csv,noheader,nounits 2>/dev/null | head -1 | tr ',' ' ' | awk '{print $1","$2}')" > /dev/null 2>&1 || true
  nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader | awk '{print "  GPU: " $0}'
fi

# ── 7. Start server ───────────────────────────────────────────────────────────
echo ""
echo "  Starting Bright Masker on http://$HOST:$PORT"
echo "  Open http://localhost:$PORT in your browser to test."
echo "  Press Ctrl+C to stop."
echo ""

if [[ "${UVICORN_RELOAD:-1}" == "0" ]]; then
  exec "$VENV/bin/uvicorn" app:app --host "$HOST" --port "$PORT"
else
  exec "$VENV/bin/uvicorn" app:app --host "$HOST" --port "$PORT" --reload
fi
