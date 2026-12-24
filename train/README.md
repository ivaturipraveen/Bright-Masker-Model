# Training (`train/`)

Two steps: **make the dataset**, then **train the model**.

```
content/messages/*.yaml ──┐
content/values.yaml ──────┼─> generate_data.py ─> data/<version>/ ─> finetune.py ─> new model
data/train_v3m/ (earlier) ┘     (checks.py)        index.html = read it here
```

| Path | What it is |
|---|---|
| `content/messages/` | **What we write:** whole messages and documents with blanks. One file per theme or author. |
| `content/values.yaml` | How the fake value of each entity is made. |
| `content/always_label.yaml` | Dates, prices, countries and US zips that every row must label. |
| `content/job_words.yaml` | When a job word is private: only when the text ties it to a person. |
| `configs/dataset.yaml` | Settings of the dataset: which earlier rows to keep, limits, test sets to keep out. |
| `configs/finetune.yaml` | Settings of the training run: base model, learning rates, epochs, hardware. |
| `generate_data.py` | Fills, labels and checks the messages, adds the earlier rows, writes the dataset. |
| `checks.py`, `values.py` | The row checks, and the maker of fake values. |
| `finetune.py`, `train_recipe.py`, `select_checkpoint.py` | Train, read the settings, pick the best epoch by F1. |
| `data/` | Datasets. Only on your machine, never in git. |

## 1. Make the dataset

```
python train/generate_data.py                              # check the messages; read them in train/data/preview.html
export MASKER_EVAL_DIR=<folder with the sealed test set>
python train/generate_data.py --out train/data/train_v4    # build; always a new folder
```

A dataset folder holds `train_gliner.json` and `dev_gliner.json` (what the trainer reads), the same rows as readable `train.jsonl` and `dev.jsonl`, `manifest.json` (counts and file hashes) and `index.html` (read every message, and see how many examples each entity has).

**To add messages,** copy an entry in `content/messages/`, change it, and run the first command. How blanks work is at the top of `generate_data.py`. A message is refused, with the reason, when it has an unknown blank, private-looking text that is not a blank, wording too close to another message or to a test set, or is longer than the model reads at a time.

**Earlier rows** are copied unchanged from the folder named in `configs/dataset.yaml`. Drop a kind of row with `leave_out`; the page lists the kinds.

## 2. Train (CUDA GPU)

```
./start.sh --data train/data/train_v4 --out models/fine_tuned/<new folder>
```

`--out` must be a new folder, so a run never overwrites a model. The dev rows are never trained on; they pick the best epoch.

## Known limits

- The model cannot return a value wider than 12 words, so long links, connection strings and keys are found by regex rules.
- Accuracy claims need a test set that was never used to choose the messages or settings.
