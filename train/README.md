# Fine-tuning data and training (`train/`)

| File | Purpose |
|---|---|
| `generate_data.py` | Original generator: 105 entity value generators and templates. Still the source of values and templates (read by `build_dataset.py`). |
| `dataset/build_dataset.py` | Builds the training dataset `train_v2` (recipe in `dataset/config.yaml`, negative vocabulary in `dataset/negatives.yaml`). |
| `dataset/dataset_core.py` | Tokenization identical to inference, exact character-offset rendering, test-data guard. |
| `dataset/fetch_nemotron.py` | Downloads the Nemotron-PII **train** split (public, CC BY 4.0) to `train/data/raw/`. |
| `finetune.py` | Trains GLiNER. `--dev-data` takes a separate dev file; the data manifest is copied next to the model. |
| `data/` | Generated data, git-ignored. Rebuilt in about 20 s; never edited by hand. |

Tests: `tests/training/test_dataset_core.py`, `tests/training/test_dataset_build.py`, `tests/training/test_finetune_data.py`. Test data used by the guard: `tests/fixtures/validation_v1.jsonl` (391 rows) and `tests/fixtures/validation_dataset.csv` (100 rows). **Never train on these.**

## Why `train_v2` exists (issues BM-024 .. BM-029, BM-032 in `Ask-Bart/BRIGHT_MASKER_ISSUES.md`)
- The old data tagged on `text.split()` tokens, the model splits punctuation at inference (`Smith,` vs `Smith` `,`). New rows use GLiNER's own splitter; a span not on token boundaries is dropped and counted.
- 508 hard negatives in 390,792 old rows. New: 17.7% of train rows have no PII (keywords without values, number-shaped non-PII, generic nouns), plus mixed rows with a real value and a keyword-only mention.
- The old dev set was a random 10% of the same templates. New dev set holds out whole templates.
- A guard drops any row that copies a test row (6-word-phrase overlap, exact values of 8+ chars); the build fails above 2% drops.
- Rows longer than `max_len` or with a span wider than `max_width` (read from the model config) are dropped and counted.
- Everything is counted in `manifest.json` (hashes, seed, repo commit, failures); the build is deterministic.

Contents (build of 2026-12-08, reference date 2026-12-07): 151,546 train / 6,595 dev rows, 252,220 spans, 105 entities, negatives 17.7%.
**The effect on accuracy is not measured.** Only a 48-row CPU smoke run of the trainer was done.

## Rebuild and check (about 1 minute plus the download)
```
pip install -r train/requirements-train.txt
python train/dataset/fetch_nemotron.py                       # Nemotron train parquet
python train/dataset/build_dataset.py                        # writes train/data/train_v2/ (refuses to overwrite)
python train/dataset/build_dataset.py --verify train/data/train_v2
```
Generated dates (dates of birth, clinical dates) are relative to `reference_date` in `dataset/config.yaml`, not to the day you build, so the same inputs give the same files on any day (BM-036; before this fix the data changed daily). Expected values for the inputs of 2026-12-08 (seed 20261207, reference date 2026-12-07, `entities_config.yaml` and `generate_data.py` as in the working tree of that day; a different hash means a different input, check `inputs_sha256` in the manifest before suspecting an error):
- Nemotron parquet sha256: `9cb1a88c339ab84ddbc35ccdde4f6bb713300f5585881f9e02b8db1e0dfdbece`
- `train_gliner.json`: `d8ddc6d9a192f555b08a250ec88e89a5b77d8782b12987a2460db2475f777eb7`
- `dev_gliner.json`: `086c84826831707646f797feb7f6cba67fcdcfb66dd4f047a75f68d409a4ffce`

## Train (needs a CUDA GPU; not started, waiting for the go-ahead)
```
python train/finetune.py \
  --data  train/data/train_v2/train_gliner.json \
  --dev-data train/data/train_v2/dev_gliner.json \
  --out models/fine_tuned/pii_gliner_v2 --device cuda
```
- Starts from the base `urchade/gliner_large-v2.1` (default). Do not continue from the current model: it learned the old token mismatch.
- `--out` must be a **new** folder. `models/fine_tuned/` is git-ignored; a folder like `models/pii_gliner_v2` is not, and would risk committing 1.7 GB of weights. `models/pii_gliner/` holds the current production model and is the rollback.
- Estimate: 151,546 rows x 10 epochs at the old rate (3.5 ms per row-epoch) is about 1.5 h. Estimate only.
- Before training, record `pip freeze > freeze.txt`. `requirements-train.txt` does not pin `transformers`/`accelerate` (BM-031).

## After training (do not deploy before this)
Evaluate with the gate in `Ask-Bart/masker-eval` (`/verify`, `score_v1.py`) pointing at the new model, on the 100-row set and `validation_v1`. Proposed acceptance: no regression, and fewer spurious masks, fewer falsely masked hard-negative rows, and higher exact-boundary recall than the reference (413 / 31 of 42 / 0.513). The 100-row set is no longer a clean test (BM-027); `validation_v1` is the main measure. Also check on CUDA (BM-009).

## Known limits
- GLiNER cannot output a span wider than 12 tokens: most `url_with_pii`, 23% of `precise_geolocation`, 13% of `ip_address` values. Their rows are dropped; the pattern layer covers them (BM-032).
- Label policy (`card_holder_name` vs `person_name`, BM-010) is a default in `dataset/config.yaml` (`nemotron_label_map`), not a decision.
- Nemotron contributes about 4,900 rows; rows with ambiguous labels (`date`, `url`, `county`, `gender`, ...) are dropped.
- Values are synthetic (Faker and fixed pools): real-world noise is thin.
- The negative vocabulary was written after the v1 errors were seen, so v1 is not fully blind for those words.
