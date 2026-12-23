# Bright Masker

Finds private values in text (names, cards, ids, keys, addresses: 141 entities) and replaces each with a token such as `{PERSON:1}`.
One fine-tuned GLiNER model finds the values; regexes with checksums confirm the ones that can be proven.

## How it works

```
 Text in (+ entities selected)
        |
        v
 Gate            size, busy, deadline: 422 / 429 / 503                      app.py
        v
 Read            the original text + an offset map for the reading copy     masker/text.py
        |
        +---> Regexes    17 entities proven by their format                 masker/patterns.py
        +---> Model      one GLiNER model, all entities (same time)         masker/model.py
        v
 Check           checksum / format: confirm or veto                         masker/validators.py
        v
 Merge           one fixed rule; the order of arrival changes nothing       masker/merge.py
        v
 Repeats         every other mention of a found value                       masker/merge.py
        v
 Mask            on the original text                                       masker/pipeline.py
        v
 Self-check      a provable value still visible: 503                        masker/pipeline.py
        v
 Masked text out (+ start/end of every value)
```

- **Merge rule:** a proven value beats a model value; then the higher model score; then the longer value. `priority` in `config.yaml` only decides
  between two proven values.
- **Second question:** the model is asked once more about words the merge left over and about values whose label failed its check. A value that
  still has no label is masked as `unique_id`; a failed check never makes a model value visible.
- **Fail closed:** any step that fails gives an error, never unmasked text.

## Run

Python 3.11 or newer.

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --port 8000          # on a Mac: DEVICE=cpu .venv/bin/uvicorn ...
```

Open http://127.0.0.1:8000 for the test page, or:

```
curl -s localhost:8000/mask -H 'Content-Type: application/json' -d '{"text": "Olivia Martin, olivia@example.com"}'
```

The API is described in [docs/API.md](docs/API.md).

### Model weights

Weights are not in git (1.8 GB each). Put each model's four files (`gliner_config.json`, `pytorch_model.bin`, `tokenizer.json`,
`tokenizer_config.json`) in its folder:

| `model` | Folder | Base model | Entities | Cut-off |
|---|---|---|---|---|
| `nvidia` (default) | `models/pii_gliner_nvidia` | `nvidia/gliner-PII`, fine-tuned with `train/` | 141 | 0.3 |
| `urchade` | `models/pii_gliner_urchade` | `urchade/gliner_large-v2.1`, fine-tuned earlier | 105, plus 7 by regex | 0.35 |

Switch with `model:` in `config.yaml` or the environment variable `MODEL`. Nothing else has to change.

## Configuration

Everything the service uses is in [config.yaml](config.yaml): the model switch, limits, and the entities with their label, token, regexes and check.
A wrong entry stops the start with a message. The values under `service:` can also be set by environment variables of the same name in capitals.

## Train and measure

[train/README.md](train/README.md) describes the dataset, the training run and how accuracy is measured.

```
.venv/bin/pip install -r train/requirements-train.txt
.venv/bin/pytest                                                          # service and training tests
.venv/bin/python train/evaluate.py tests/fixtures/validation_v1.jsonl     # accuracy with the real model
```

## Known limits

- The model misses values and mislabels some; the self-check only covers the 17 entities a regex can prove. Do not promise 100%.
- A model value has at most 12 words. Longer values (keys, tokens, URLs) rely on the regexes.
- Built and tested for English / Latin-script text.
- The API has no login: run it on a private network. `/mask` returns the values it found, so treat its answers as private data.
- Not load-tested yet. After a deadline the client gets 503, but a model call that already runs finishes in the background.
