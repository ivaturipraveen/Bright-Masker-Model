# API

Interactive version: `/docs` on the running service.

## POST /mask

```json
{"text": "Olivia Martin, olivia@example.com", "entity_ids": ["person_name", "email_address"]}
```

`entity_ids` is optional. Missing or empty means every entity, except those marked `on_request_only` in `config.yaml`: first and last name are found
only when a request names them; otherwise a name is one `person_name`.

```json
{
  "masked_text": "{PERSON:1}, {EMAIL:1}",
  "original_text": "Olivia Martin, olivia@example.com",
  "spans": [
    {"entity_id": "person_name", "display_name": "Person / Full Name / Alias", "original": "Olivia Martin", "masked": "{PERSON:1}",
     "confidence": 0.99, "source": "ner", "strategy": "redact", "start": 0, "end": 13}
  ],
  "stats": {"total_ms": 180.2, "spans_pattern": 1, "spans_ner": 2, "spans_total": 2},
  "response_time_ms": 181.0
}
```

- `start` and `end` (exclusive) are positions in the submitted text. Everything outside the values is returned exactly as it was sent.
- The same value gets the same token within one request. Numbers start at 1 in every request.
- `source` is `ner` (the model) or `pattern` (a regex).

| Status | Meaning | What to do |
|---|---|---|
| 422 | empty text, text over `max_text_chars`, or an unknown entity id | fix the request |
| 429 | `max_inflight` requests are already running | retry after the `Retry-After` header |
| 503 | a step failed, took too long, or the self-check found a value still visible | retry; never use the unmasked text instead |

## GET /entities

`{"categories": [...], "entities": [...]}`: what the running model can find. Each entity has its `id`, `display_name`, `description`, `token`,
`policy`, `category`, `found_by` (`model`, `regex`) and `on_request_only`.

## GET /health

`{"status": "ok", "model": "nvidia", "model_name": "...", "threshold": 0.3, "entities": 141}`. Answers only after the model has loaded and masked a warm-up text.
