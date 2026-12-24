# Bright Masker — PII Detection

GLiNER-based PII detection. Fine-tuned on 105 entity types across HIPAA, PCI-DSS, General, Law Enforcement, and Transportation. No LLM, no external API calls — fully local.

**Hardware:** a CUDA GPU is recommended for production (about 2.5 GB of GPU memory in service). CPU is supported; on Apple silicon set `GLINER_DEVICE=cpu`.

---

## Documentation

| File | What it covers |
|---|---|
| `docs/API_DOCS.md` | every endpoint, request and response fields, errors |
| `docs/INTEGRATION_GUIDE.md` | how a client application calls the masker |
| `train/README.md` | how the model is fine-tuned and how the training data is built |

## Project Layout

```
app.py                  FastAPI service (the API)
main.py                 command-line tool (mask a file or a string)
config.py               settings (env vars) and entity loading
entities_config.yaml    the single list of entities: labels, patterns, policies
model_profiles.yaml     model profiles; the profile is chosen with MODEL_MODE
model_profile.py        activates a model profile (MODEL_MODE / MODEL_PROFILE)
pipeline/               preprocess, pattern layer (regex), NER layer (GLiNER), span merger, label check, masking
strategies/, utils/     masking strategies and shared helpers
scripts/                maintenance scripts (pattern review, key tools)
static/                 the built-in web page
data/                   rule and label data files (label groups, merger rules, currency codes, label look-alike maps) and small validation sets
tests/                  unit, integration and training tests
train/                  training data builders and fine-tuning code
docs/                   API and integration documentation
models/                 model weights (not in git)
run.sh                  start the server; start.sh starts a GPU training run
```

## How It Works

```
Request → Pattern Layer (Presidio + Regex) ─┐
                                              ├─ Merge → (optional label check) → Masking → Response
Request → NER Layer (GLiNER Fine-tuned)    ─┘
```

Both layers run in parallel. Results are merged and masked using rules from `entities_config.yaml`. An optional label check (`LABEL_RESOLVER_ENABLED=1`, off by default) is a second pass of the same model that confirms or corrects the label of each merged span; it never moves a span and never removes a mask.

**Only what is asked for is searched.** A request can name the entities it wants (`entity_ids`). The pattern layer, Presidio and the model's labels then run for those entities only, plus the few helper entities that can turn into one of them. A request without `entity_ids` searches every enabled entity.

**GPU inference strategy:** On CUDA, all labels run in a single forward pass (fp16 + TF32 + cuDNN benchmark). On CPU, label groups run in parallel via a thread pool.

---

## Entity Types — 105 Total

| Group | Count | Examples |
|-------|-------|---------|
| People & Contact | 21 | person_name, physician_name, phone, email, DOB, IP, device ID |
| Address | 5 | street_address, city, state, zipcode, geolocation |
| Government IDs & Medical | 24 | SSN, passport, driver's license, MRN, NPI, DEA, medication |
| Financial | 19 | credit card, bank account, routing, IBAN, card PIN, transaction ID |
| Legal & Criminal | 21 | case number, claim, arrest record, warrant, sex offender report |
| Education & Travel | 15 | student ID, university, flight number, booking reference, hotel |

All entities are defined in `entities_config.yaml` — the single source of truth.

---

## Running Locally

```bash
# 1. Copy and fill in .env
cp .env.example .env
# Edit .env — add AWS keys, ENCRYPTION_KEY

# 2. Start server (weights auto-downloaded from S3 if not present)
./run.sh
```

Open `http://localhost:8000`

### .env — Required Keys

```env
AWS_ACCESS_KEY_ID=your-key
AWS_SECRET_ACCESS_KEY=your-secret
AWS_DEFAULT_REGION=us-east-1
S3_BUCKET=brightmasker
S3_MODEL_PREFIX=models/pii_gliner

FINE_TUNED_MODEL_PATH=models/pii_gliner
GLINER_THRESHOLD=0.35

ENCRYPTION_KEY=change-this-to-a-random-secret-key
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO

# Leave empty to disable the remote comparison panel
RUNPOD_BASE_URL=
```

### .env — Optional Settings

Every setting is an environment variable, read from `.env` or from the system environment (the system environment wins). Defaults are in `config.py`; `.env.example` lists them with comments.

| Variable | Default | What it does |
|---|---|---|
| `MODEL_MODE` | `nvidia` | **The switch.** `nvidia`: NVIDIA fine-tune, 141 entities, new design. `urchade`: earlier fine-tune, 105 entities, earlier design. See `model_profiles.yaml`. |
| `NVIDIA_MODEL_PATH` | `models/pii_gliner_nvidia` | Weights folder of the NVIDIA model. Point it to a new folder after training and restart. |
| `NVIDIA_S3_MODEL_PREFIX` | `models/<weights folder>` | Its folder in the S3 bucket. `FINE_TUNED_MODEL_PATH`, `S3_MODEL_PREFIX` and `GLINER_THRESHOLD` belong to urchade. |
| `NVIDIA_THRESHOLD` | `0.3` | Its cut-off. |
| `MASK_DESIGN` | by model | Overrides the masking design: `proposed` or `current`. |
| `NER_LABEL_SUBSET` | `1` | When a request names entities, the model is given only their labels. `0` gives it every label. |
| `LABEL_RESOLVER_ENABLED` | `0` | `1` turns on the label check described above. |
| `MASK_TOKEN_STYLE` | `{{{label}:{n}}}` | Shape of the mask token, for example `{PERSON:1}`. Use `{label}` and `{n}` once each; empty keeps each entity's own `format`. |
| `GLINER_DEVICE` | auto | `cuda`, `mps` or `cpu`. |
| `NER_MAX_CONCURRENCY` | `4` | Model calls in flight at once. |
| `MASK_MAX_INFLIGHT` | `0` | Requests in flight before the service answers 429 (0 = no limit). |
| `MASK_DEADLINE_SEC` | `60` | A slower `/mask` request gets 503 (0 = no limit). |
| `MAX_TEXT_CHARS` | `500000` | Longest text accepted. |
| `ENTITY_IDS_MAX` | `1000` | Most entity ids accepted in one request. |
| `UVICORN_RELOAD` | `1` | Auto-restart on code changes. Set `0` in production. |

A malformed setting or data file stops the service at start with a clear message; it never falls back silently.

> **Local only:** `run.sh` defaults to `--reload` (auto-restarts on code changes). Set `UVICORN_RELOAD=0` to disable for production.

---

## Deploying on RunPod

### Recommended GPU

| GPU | VRAM |
|-----|------|
| **RTX 4090** | 24 GB |
| RTX A4000 | 16 GB |
| A100 40GB | 40 GB |

Model is 1.7 GB (850 MB in fp16) — any GPU with ≥ 8 GB VRAM works.

### RunPod Setup

1. Create pod with **RunPod PyTorch 2.x** template, RTX 4090, Network Volume attached
2. Set environment variables in the RunPod panel (same keys as `.env` above) — add `UVICORN_RELOAD=0` for production
3. Set **Container Start Command**:

```bash
bash -c "if [ -d /workspace/pii-model ]; then cd /workspace/pii-model && git pull; else git clone https://github.com/ivaturipraveen/Bright-Masker-Model.git /workspace/pii-model && cd /workspace/pii-model; fi && bash /workspace/pii-model/run.sh"
```

`run.sh` will automatically:
- Install dependencies
- Download weights from `s3://brightmasker/models/pii_gliner/` if not present
- Set NVIDIA persistence mode + max GPU clocks
- Start the server on port 8000

### Releasing a New Version

Do not update the running folder in place. With `UVICORN_RELOAD=1` a `git pull` restarts the live service at once.

1. Clone the new version into a new folder on the volume and start it with its own venv on another port, with `UVICORN_RELOAD=0`.
2. Check `GET /health`, then send test requests to `POST /mask` and compare the output with the running version.
3. Switch the port, or the URL your clients use, to the new service.
4. Keep the previous folder and its start command until the new version has run cleanly; rolling back is starting the old one again.

---

## Model Weights (S3)

Weights are stored in S3 and auto-downloaded at startup. No manual transfer needed.

```
s3://brightmasker/models/pii_gliner/pytorch_model.bin     (~1.7 GB)
s3://brightmasker/models/pii_gliner/gliner_config.json
s3://brightmasker/models/pii_gliner/tokenizer.json
s3://brightmasker/models/pii_gliner/tokenizer_config.json
```

To push updated weights to S3 after retraining:

```python
import boto3
from pathlib import Path

s3 = boto3.client('s3')
for f in ['pytorch_model.bin', 'gliner_config.json', 'tokenizer.json', 'tokenizer_config.json']:
    s3.upload_file(f'models/pii_gliner/{f}', 'brightmasker', f'models/pii_gliner/{f}')
```

---

## Training on RunPod (A100)

The full recipe, data builders and options are in `train/README.md`.

### Recommended GPU for Training

| GPU | VRAM |
|-----|------|
| A100 SXM 80 GB | 80 GB |
| H100 80 GB | 80 GB |

### Steps

```bash
# On RunPod A100
cd /workspace
git clone https://github.com/ivaturipraveen/Bright-Masker-Model.git pii-model
cd pii-model
./start.sh --data train/data/<dataset> --out models/fine_tuned/<new folder>
```

Training runs the current recipe (see `train/README.md`): make the dataset with `train/generate_data.py` and copy its folder to the GPU machine, then fine-tune from `nvidia/gliner-PII` with `train/configs/finetune.yaml`. The last step picks the best epoch by dev F1 (`train/select_checkpoint.py`). `--out` must be a new folder; the serving model is never overwritten.

### start.sh Options

```bash
./start.sh --data train/data/<dataset> --out models/fine_tuned/run1                   # A100 preset
./start.sh --data train/data/<dataset> --out models/fine_tuned/run2 --hardware gpu24  # hardware preset from the recipe
./start.sh --data train/data/<dataset> --out models/fine_tuned/run3 --base-model <checkpoint>   # continue from another checkpoint
```

### After Training — Upload to S3

```bash
# start.sh ends with select_checkpoint.py, which reports the best epoch by dev F1; upload that epoch's folder

# Push to S3
pip install boto3
python3 -c "
import boto3
s3 = boto3.client('s3', aws_access_key_id='KEY', aws_secret_access_key='SECRET', region_name='us-east-1')
for f in ['pytorch_model.bin','gliner_config.json','tokenizer.json','tokenizer_config.json']:
    print(f'Uploading {f}...')
    s3.upload_file(f'models/pii_gliner/{f}', 'brightmasker', f'models/pii_gliner/{f}')
print('Done')
"
```

---

## Adding a New Entity

1. Add to `entities_config.yaml`:
```yaml
- id: my_new_entity
  display_name: My New Entity
  gliner_label: "my new entity natural description"
  enabled: true
  policy: [general]
  priority: 5
  masking:
    strategy: redact
    format: "[MY ENTITY {n}]"
```

2. Retrain on RunPod:
```bash
./start.sh --data train/data/<dataset> --out models/fine_tuned/<new folder>
```

3. Upload new weights to S3 and restart inference pod.

---

## Testing and Validation

```bash
.venv/bin/python -m pytest tests          # unit and integration tests
```

`scripts/verify_and_debug_pipeline.py` runs an end-to-end check: it calls the `/mask` API for every row of `tests/fixtures/validation_dataset.csv` and has an OpenAI model judge each result pass or fail. It needs `MASK_API_BASE_URL` and `OPENAI_API_KEY` in `.env`; results are written outside the repository.

---

## API

```bash
# Mask text
curl -X POST http://localhost:8000/mask \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient John Smith, DOB 07/15/1985, SSN 078-05-1120"}'

# Mask only the named entities
curl -X POST http://localhost:8000/mask \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient John Smith, DOB 07/15/1985, SSN 078-05-1120", "entity_ids": ["person_name", "ssn"]}'

# Health check
curl http://localhost:8000/health
```

Response:
```json
{
  "masked_text": "Patient {PERSON:1}, DOB {DATE:1}, SSN {SSN:1}",
  "original_text": "Patient John Smith, DOB 07/15/1985, SSN 078-05-1120",
  "spans": [...],
  "stats": { "total_ms": 52, "ner_ms": 48, "pattern_ms": 4, "spans_total": 3 },
  "response_time_ms": 52
}
```

With `entity_ids` set to `person_name` and `ssn`, the date is left as written: `Patient {PERSON:1}, DOB 07/15/1985, SSN {SSN:1}`.

---

## Project Structure

```
entities_config.yaml     ← entity definitions (single source of truth)
run.sh                   ← inference server (local + RunPod)
start.sh                 ← GPU training entry point (RunPod A100)
requirements.txt
.env.example             ← copy to .env and fill in

pipeline/
  ner_layer.py           ← GLiNER inference (CUDA: flat fp16 | CPU: parallel groups)
  pattern_layer.py       ← Presidio + regex (runs parallel to NER)
  orchestrator.py        ← asyncio.gather(pattern, ner) → merge → label check → mask
  span_merger.py         ← deduplication, confidence-based conflict resolution
  label_resolver.py      ← label check on merged spans
  masking_engine.py      ← applies masking strategy from entities_config.yaml

data/
  ner_label_groups.yaml  ← which labels go to the model together (CPU)
  merger_rules.yaml      ← entity-id sets and word lists used by the merger
  label_candidates/      ← look-alike label maps for the label check, one per model

train/
  content/               ← the messages we write, and how fake values are made
  generate_data.py       ← makes the training dataset from them
  finetune.py            ← GLiNER fine-tuning (A100/GPU/MPS/CPU auto-detected)

models/
  pii_gliner/            ← weights (gitignored, downloaded from S3 at startup)
    pytorch_model.bin    ← 1.7 GB fine-tuned weights
    gliner_config.json
    tokenizer.json
    tokenizer_config.json

strategies/
  masking_strategies.py  ← redact / substitute / hash / partial_redact / encrypt
static/                  ← web UI
app.py                   ← FastAPI application
config.py                ← configuration (settings read from env / .env)
```

**Gitignored:** `.env` · `models/pii_gliner/` · `train/data/` · `.venv/`
