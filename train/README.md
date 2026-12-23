# Training data and fine-tuning (`train/`)

Builds the dataset for fine-tuning the masker's GLiNER model and trains it. Everything tunable is in two recipe files; no value lives in code.

## Layout

| Path | Purpose |
|---|---|
| `configs/dataset.yaml` | The dataset recipe: sources, quotas, label policy, leak guard, synthetic-data settings. One resolved file. |
| `configs/finetune.yaml` | The training recipe: base model, learning rates, epochs, label sampling, hardware presets. |
| `dataset/build_dataset.py` | Builds the dataset from the recipe (`--config`, `--verify`). Deterministic; writes a manifest with hashes, seed and failure counts. |
| Helpers | `dataset_core.py` (tokenization identical to inference, exact offsets, test-data guard), `text_cleaning.py` (same reading step as the service), `external_sources.py`, `name_scheme.py`. |
| `dataset/*_rows.py`, `*_generators.py` | Row sources: names, overlap/contrast rows, date and context rows, value generators for the added entities. |
| `dataset/data/*.yaml` | Word lists, frames, patterns and the entity registry used by the row sources. |
| `synth/` | Synthetic data engine (domains x document styles x frames/cues x typed values) with matched contrast sets, hard negatives and a pre-flight quality gate. |
| `dataset/entity_templates.py` | Value generators and sentence templates of the base entities, and fixed hard-negative sentences. |
| `finetune.py`, `train_recipe.py`, `select_checkpoint.py` | Trainer, recipe helpers, best-epoch selection by dev F1. |
| `evaluate.py` | Accuracy of the whole service (model, regexes, merge) on a labelled test set. |
| `data/` | Local only, git-ignored: `raw/` (public sources) and `builds/` (generated datasets). |

Tests live in `tests/training/`. The builder's unit tests use frozen recipes in `tests/fixtures/dataset_recipe_*.yaml` so they do not depend on the production recipe.

## Build

```
pip install -r train/requirements-train.txt
python train/dataset/fetch_nemotron.py                              # public Nemotron-PII train split (CC BY 4.0)
python train/dataset/build_dataset.py --config train/configs/dataset.yaml
python train/dataset/build_dataset.py --verify train/data/builds/<version>
```

The build refuses to overwrite an existing output folder. Dates are relative to `reference_date` in the recipe, so the same inputs give the same files.

## Train (CUDA GPU required)

```
python train/finetune.py --hardware a100 --out models/runs/<new folder> \
  --data train/data/builds/<version>/train_gliner.json --dev-data train/data/builds/<version>/dev_gliner.json
python train/select_checkpoint.py --run models/runs/<new folder> --dev train/data/builds/<version>/dev_gliner.json
```

- `--out` must be a new folder, never one the service reads; `models/` is git-ignored.
- Starts from `nvidia/gliner-PII` (set in the recipe); `--base-model` continues from another checkpoint.
- Record `pip freeze` with each run. The best epoch is chosen by dev F1 (`select_checkpoint.py`), not by eval loss.

## Put a new model into service

1. Copy the four files of `models/runs/<run>/best` to a new folder under `models/`.
2. Measure it: `python train/evaluate.py <test set>` with `path:` in `config.yaml` pointing at that folder. Compare with the model in service.
3. If it is better, keep the new `path:` and restart. To go back, restore the old line.

## Data sets

| Set | Where | In git | Used for |
|---|---|---|---|
| Training and dev | `train/data/builds/<version>/` | no, built from the recipe | training, choosing the epoch |
| Public sources | `train/data/raw/` | no, downloaded | input of the build |
| `validation_v1.jsonl`, `validation_dataset.csv` | `tests/fixtures/` | yes | small regression sets |
| `validation.jsonl` | `data/validation/` | no | main test set |
| Sealed set | `$SEALED_TEST_DIR/data/validation_sealed_v1.jsonl` | no | final check, scored once |

The build needs all four test files so it can keep their texts out of the training data; it stops when one is missing.

## How the data is kept honest

- Train and dev are split by template, so no phrasing leaks from train into dev.
- A guard drops any row that copies test data (n-gram overlap and exact values); the build fails above the configured drop rate.
- Rows longer than the model window or with a span wider than the model's span width are dropped and counted.
- A per-label floor against the previous dataset stops a rebuild from silently thinning a label.
- Text goes through the same cleaning production applies, and spans are re-aligned.

## Known limits

- GLiNER cannot output a span wider than 12 tokens, so long values (URLs, connection strings, private keys) are handled by regex rules, not by the model.
- Values are synthetic (generators and fixed pools); real-world noise is thinner than in production text.
- Accuracy claims need a held-out test set that was never used to tune the recipe.
