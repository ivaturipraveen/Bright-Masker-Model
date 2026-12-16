from __future__ import annotations

import asyncio
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from config import AppConfig
from exceptions import ConfigValidationError, LayerFailureError, LayerInitError
from models.schemas import DetectedSpan
from utils.logger import get_logger
from utils.text_utils import chunk_text

log = get_logger(__name__)


# One capitalised name word: Anne-Marie, O'Brien, McDonald, José. No nested quantifier.
_NAME_WORD = r"[A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ'’]+(?:[A-Z][a-zà-öø-ÿ]+)?(?:-[A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ]+)?"
_NAME = rf"{_NAME_WORD}(?:\s+{_NAME_WORD}){{1,2}}"
# 3+ capitalised 2–3 word names separated by commas, "and", or newline bullets.
_NAME_LIST_RE = re.compile(
    rf"{_NAME}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*\n\s*[-*•]?\s*){_NAME}){{2,}}"
)
# Confirmed (Presidio-tagged) people needed in one list before its other items are trusted on the model's word alone.
_MIN_CONFIRMED_NAMES = 2
_NAME_ITEM_RE = re.compile(rf"{_NAME_WORD}(?:[ \t]+{_NAME_WORD}){{1,2}}")

# Semantic label groups used on CPU/MPS — parallel thread pool, one group per core.
# Kept ≤25 labels per group to prevent GLiNER accuracy degradation on CPU.
# On CUDA these are ignored; all labels go in a single flat call instead.
_SEMANTIC_GROUPS: list[list[str]] = [
    # Group 1 — People + contact (21)
    [
        "person_name", "physician_name", "date_of_birth", "physical_characteristics",
        "signature", "username", "race", "racial_ethnic_origin", "religion",
        "biometric_facial_recognition", "biometric_iris_scan",
        "biometric_voiceprint", "biometric_dna", "fingerprint",
        "phone_number", "fax_number", "email_address", "url_with_pii",
        "ip_address", "device_identifier", "cookie_session_token",
    ],
    # Group 2 — Address (5 — small so city_name gets full attention)
    [
        "street_address", "city_name", "us_state", "zipcode", "precise_geolocation",
    ],
    # Group 3 — Government IDs + medical + employment (24)
    [
        "ssn", "passport_number", "drivers_license", "state_id_number",
        "tax_id_number", "medical_license_number", "dea_number", "npi_number",
        "license_plate", "vehicle_vin", "vehicle_registration", "application_id",
        "medical_record_number", "health_plan_beneficiary_number",
        "insurance_policy_number", "medication_name", "clinical_date",
        "insurance_company_name", "hospital_name",
        "employee_id", "organization_name", "employment_history",
        "performance_evaluation", "bart_employee_id",
    ],
    # Group 4 — Financial (19)
    [
        "bank_account_number", "bank_routing_number", "credit_card_number",
        "card_expiration_date", "card_last4", "card_type", "card_track_data",
        "card_pin", "card_cryptogram", "card_iin_bin", "card_holder_name",
        "card_service_code", "iban", "swift_bic_code", "financial_amount",
        "transaction_id", "merchant_id", "terminal_id", "billing_number",
    ],
    # Group 5 — Legal + criminal records (21)
    [
        "case_number", "claim_number", "court_name", "law_firm_name",
        "incident_report", "driver_history",
        "arrest_record", "chri", "fbi_number", "incarceration_info",
        "parole_record", "probation_record", "supervised_release",
        "warrant_data", "wanted_person_report", "foreign_fugitives",
        "gang_terrorist_member", "sex_offender_report",
        "missing_person_report", "protection_orders", "identity_theft_victims",
    ],
    # Group 6 — Education + travel + misc (15)
    [
        "student_id", "university_name", "student_records_ferpa",
        "flight_number", "booking_reference", "hotel_name", "bank_name",
        "stolen_articles", "stolen_boats", "stolen_guns", "stolen_license_plate",
        "stolen_securities", "stolen_vehicle", "password", "confidential",
    ],
]


def _best_device() -> str:
    forced = os.getenv("GLINER_DEVICE", "").lower()
    if forced in ("cuda", "mps", "cpu"):
        return forced
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        pass
    return "cpu"


class NerLayer:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._model: Any = None
        self._model_name: str = ""
        self._device: str = "cpu"
        self._label_groups: list[list[str]] = []  # CPU/MPS: parallel groups
        self._flat_labels: list[str] = []          # CUDA: single flat call
        self._pool: ThreadPoolExecutor | None = None
        # One cap for every request that uses this layer (BM-040); a per-request cap would
        # let N simultaneous requests run N x cap GLiNER calls.
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

    def _semaphore(self) -> asyncio.Semaphore:
        # A semaphore belongs to one event loop; process_sync() starts a new loop per call.
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(self._config.ner_max_concurrency), loop
        return self._sem

    def _build_labels(self) -> None:
        label_map = self._config.gliner_label_to_entity_id
        id_to_label: dict[str, str] = {v: k for k, v in label_map.items()}

        # Build semantic groups (CPU/MPS path)
        groups: list[list[str]] = []
        assigned_ids: set[str] = set()
        for template_group in _SEMANTIC_GROUPS:
            group_labels = [id_to_label[eid] for eid in template_group if eid in id_to_label]
            if group_labels:
                groups.append(group_labels)
                assigned_ids.update(eid for eid in template_group if eid in id_to_label)

        # Remaining entities not in any semantic group → overflow batches of 25
        remaining = [id_to_label[eid] for eid in id_to_label if eid not in assigned_ids]
        for i in range(0, len(remaining), 25):
            groups.append(remaining[i : i + 25])

        self._label_groups = groups
        self._flat_labels = [label for group in groups for label in group]

        log.info(
            "ner_labels_built",
            total=len(self._flat_labels),
            groups=len(groups),
            group_sizes=[len(g) for g in groups],
            device=self._device,
            strategy="flat_single_call" if self._device == "cuda" else "parallel_groups",
        )

    def _load_model(self) -> None:
        try:
            from gliner import GLiNER
        except ImportError as exc:
            raise LayerInitError("gliner not installed — run: pip install gliner") from exc

        self._device = _best_device()

        fine_tuned = self._config.fine_tuned_model_path
        if fine_tuned:
            model_path = Path(fine_tuned)
            if not model_path.is_absolute():
                model_path = Path(__file__).parent.parent / fine_tuned
            if not model_path.exists():
                # BM-012: no silent fallback to the base model; an empty FINE_TUNED_MODEL_PATH
                # is the explicit way to ask for it.
                raise ConfigValidationError(
                    f"FINE_TUNED_MODEL_PATH points to {model_path}, which does not exist. "
                    "Provide the weights, or set FINE_TUNED_MODEL_PATH= (empty) to use the base model.")
            self._model_name = str(model_path)
            log.info("gliner_loading_finetuned", path=self._model_name, device=self._device)
        else:
            self._model_name = self._config.gliner_model_name

        log.info("gliner_loading", model=self._model_name, device=self._device)
        self._model = GLiNER.from_pretrained(self._model_name)
        try:
            self._model.to(self._device)
            self._model.eval()  # disable dropout — required for deterministic inference
            if self._device == "cuda":
                import torch
                # fp16: halves VRAM (~850 MB) and speeds up tensor ops on RTX/A100
                self._model.half()
                # TF32: uses tensor cores for matrix multiplies — free speedup on Ampere+
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                # cuDNN benchmark: finds fastest conv algorithm for this input shape
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False
                log.info("gliner_cuda_optimized",
                         fp16=True, tf32=True, cudnn_benchmark=True)
        except Exception:
            pass
        log.info("gliner_loaded", model=self._model_name, device=self._device)

        self._build_labels()

        # CPU + MPS: thread pool for parallel group inference.
        # CUDA: no pool needed — single flat call is faster than concurrent CUDA threads.
        if self._device in ("cpu", "mps"):
            n_workers = min(len(self._label_groups), (os.cpu_count() or 4))
            self._pool = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="ner_grp")
            log.info("ner_pool_created", device=self._device, workers=n_workers)

    def _warmup(self) -> None:
        dummy = "John Smith, 078-05-1120, john@example.com, 123 Main St."
        if self._device == "cuda":
            # Single flat warmup — primes CUDA kernels for the full label set (fp16)
            try:
                self._run_flat_cuda(dummy)
            except LayerFailureError as exc:      # a GPU that cannot run inference must not start "healthy"
                raise LayerInitError("NER CUDA warmup failed") from exc
        elif self._pool is not None:
            # Parallel warmup for CPU/MPS — one future per group
            futures = [
                self._pool.submit(self._model.predict_entities, dummy, group,
                                  self._config.gliner_floor)
                for group in self._label_groups
            ]
            for f in futures:
                try:
                    f.result()
                except Exception as exc:
                    log.error("ner_warmup_failed", error=type(exc).__name__)
                    raise LayerInitError("NER warmup failed") from exc
        log.info("ner_warmup_done", strategy="flat" if self._device == "cuda" else "grouped")

    async def initialize(self) -> None:
        await asyncio.to_thread(self._load_model)
        await asyncio.to_thread(self._warmup)

    def _run_group(self, chunk: str, labels: list[str]) -> list[dict]:
        try:
            return self._model.predict_entities(
                chunk, labels, threshold=self._config.gliner_floor
            )
        except Exception as exc:
            # [] would read as "no PII here" and the text would go out unmasked (BM-080): fail the request.
            log.error("ner_group_failed", n_labels=len(labels), error=type(exc).__name__)
            raise LayerFailureError("NER label group failed") from exc

    def _run_flat_cuda(self, chunk: str, labels: Optional[list[str]] = None) -> list[dict]:
        """CUDA path: single forward pass covering all 105 labels with fp16 + no_grad."""
        try:
            import torch
            ctx = torch.cuda.amp.autocast(dtype=torch.float16)
            with torch.no_grad(), ctx:
                return self._model.predict_entities(
                    chunk, self._flat_labels if labels is None else labels, threshold=self._config.gliner_floor
                )
        except Exception as exc:
            log.error("ner_cuda_flat_failed", error=type(exc).__name__)
            raise LayerFailureError("NER CUDA pass failed") from exc

    def _score_windows_sync(self, windows: list[str], labels: list[str]) -> list[list[dict]]:
        """The label resolver's question (BM-185): with ONLY `labels`, which entities does the model see in each window?"""
        if self._model is None:
            raise LayerFailureError("NER model is not loaded")
        floor = self._config.label_resolver_min_score
        try:
            import contextlib
            import torch
            ctx = torch.cuda.amp.autocast(dtype=torch.float16) if self._device == "cuda" else contextlib.nullcontext()
            with torch.no_grad(), ctx:
                batch = getattr(self._model, "batch_predict_entities", None)
                if batch is not None:
                    return batch(list(windows), list(labels), threshold=floor)
                return [self._model.predict_entities(w, list(labels), threshold=floor) for w in windows]
        except Exception as exc:
            log.error("ner_score_windows_failed", n_windows=len(windows), error=type(exc).__name__)
            raise LayerFailureError("NER window scoring failed") from exc

    async def score_windows(self, windows: list[str], labels: list[str]) -> list[list[dict]]:
        """Score short windows with a restricted label set, sharing the layer's concurrency cap (BM-040) and running off the event loop."""
        async with self._semaphore():
            return await asyncio.to_thread(self._score_windows_sync, windows, labels)

    def _labels_for(self, entity_ids: Optional[frozenset[str]]) -> tuple[list[list[str]], list[str]]:
        """(label groups, flat label list) for one request (BM-191). With NER_LABEL_SUBSET on and a selection: the prebuilt groups filtered to the
        selected entities' labels, empty groups dropped, order kept. Otherwise the prebuilt lists themselves. Never assigns to self: a request's labels
        are arguments, so simultaneous requests cannot see each other's."""
        if entity_ids is None or not self._config.ner_label_subset:
            return self._label_groups, self._flat_labels
        by_id = self._config.entities_by_id
        keep = {by_id[i].gliner_label for i in entity_ids if i in by_id and by_id[i].gliner_label}
        groups = [g for g in ([l for l in grp if l in keep] for grp in self._label_groups) if g]
        return groups, [l for g in groups for l in g]

    def _predict_chunk(self, chunk: str, offset: int, groups: Optional[list[list[str]]] = None,
                       flat: Optional[list[str]] = None) -> list[DetectedSpan]:
        if not self._model:
            return []
        groups = self._label_groups if groups is None else groups
        flat = self._flat_labels if flat is None else flat
        if not groups:
            return []

        label_map = self._config.gliner_label_to_entity_id

        if self._device == "cuda":
            # Single call — GPU scores all 105 labels in one forward pass (fp16).
            # Text encoded once; all label embeddings computed simultaneously.
            raw_results = [self._run_flat_cuda(chunk, flat)]
        elif self._pool is not None:
            # CPU/MPS: parallel groups via thread pool
            futures = [self._pool.submit(self._run_group, chunk, group)
                       for group in groups]
            raw_results = [f.result() for f in futures]
        else:
            # Fallback: sequential (should not normally be hit)
            raw_results = [self._run_group(chunk, group) for group in groups]

        # Merge — keep highest-confidence span per (start, end, label)
        best: dict[tuple[int, int, str], dict] = {}
        for group_result in raw_results:
            for ent in group_result:
                key = (ent["start"], ent["end"], ent["label"])
                if key not in best or ent["score"] > best[key]["score"]:
                    best[key] = ent

        g = self._config.gliner_threshold
        thr = {eid: g if cfg.gliner_threshold is None else cfg.gliner_threshold
               for eid, cfg in self._config.entities_by_id.items()}
        spans: list[DetectedSpan] = []
        for ent in best.values():
            entity_id = label_map.get(ent["label"])
            if not entity_id:
                continue
            if ent["score"] < thr.get(entity_id, g):
                continue
            entity_cfg = self._config.entities_by_id.get(entity_id)
            if not entity_cfg:
                continue
            spans.append(DetectedSpan(
                text=ent["text"],
                start=offset + ent["start"],
                end=offset + ent["end"],
                entity_id=entity_id,
                display_name=entity_cfg.display_name,
                confidence=float(ent["score"]),
                source="ner",
                # NER detections have no keyword anchor — match_length
                # equals the value width. Keyword-anchored pattern
                # matches will outrank these via the merger tiebreaker.
                match_length=ent["end"] - ent["start"],
                detector="gliner",
            ))

        return spans

    def _rescan_name_lists(
        self, text: str, ner_spans: list[DetectedSpan], pattern_spans: list[DetectedSpan],
        entity_ids: set[str] | None = None,
    ) -> list[DetectedSpan]:
        """GLiNER returns nothing (or one span over the whole list) for name lists
        like "Kevin Brown, Hope Rivera, Wei Chen". Re-check each list item on its
        own. Only items the pattern layer (Presidio) also tagged as a person are
        kept: on their own, street names like "Powell Street" also score as people.
        """
        label = next((k for k, v in self._config.gliner_label_to_entity_id.items()
                      if v == "person_name"), None)
        regions = [m.span() for m in _NAME_LIST_RE.finditer(text)]
        if self._model is None or label is None or not regions:
            return ner_spans
        cfg = self._config.entities_by_id["person_name"]
        inside = lambda s: any(s.start < e and s.end > b for b, e in regions)
        # Drop NER spans that swallow several list items into one.
        out = [s for s in ner_spans if not (inside(s) and ("," in s.text or "\n" in s.text))]
        # One GLiNER call per list item (~100 ms each on CPU): skip it when the
        # caller did not select person_name, the re-found names would be dropped anyway.
        if entity_ids is not None and "person_name" not in entity_ids:
            return out
        is_person = lambda st, en: any(p.entity_id == "person_name" and p.start < en and p.end > st
                                       for p in pattern_spans)
        for b, e in regions:
            items = list(_NAME_ITEM_RE.finditer(text, b, e))
            # A list where several items are confirmed people is a list of names: then trust
            # the model alone for the rest, so a name Presidio misses (Anne-Marie Dubois) does not leak.
            trust_all = sum(is_person(*it.span()) for it in items) >= _MIN_CONFIRMED_NAMES
            for it in items:
                st, en = it.span()
                if not trust_all and not is_person(st, en):
                    continue
                hits = [r for r in self._run_group(it.group(), [label]) if r["text"] == it.group()
                         and r["score"] >= self._config.gliner_threshold_for("person_name")]
                if hits:
                    out.append(DetectedSpan(
                        text=it.group(), start=st, end=en, entity_id="person_name",
                        display_name=cfg.display_name,
                        confidence=float(max(r["score"] for r in hits)),
                        source="ner", match_length=en - st, detector="gliner",
                    ))
        return out

    async def rescan_name_lists(
        self, text: str, ner_spans: list[DetectedSpan], pattern_spans: list[DetectedSpan],
        entity_ids: set[str] | None = None,
    ) -> list[DetectedSpan]:
        try:
            async with self._semaphore():          # same cap as analyze(): one GLiNER call per list item must not bypass it (BM-189)
                return await asyncio.to_thread(
                    self._rescan_name_lists, text, ner_spans, pattern_spans, entity_ids)
        except Exception as exc:
            log.error("ner_name_list_rescan_failed", error=str(exc))
            raise LayerFailureError("NER name-list rescan failed") from exc

    async def analyze(self, text: str, entity_ids: Optional[frozenset[str]] = None) -> list[DetectedSpan]:
        if self._model is None:
            return []
        groups, flat = self._labels_for(entity_ids)
        if not groups and groups is not self._label_groups:        # a subset with no model label: nothing to ask (the default path is untouched)
            return []
        extra = () if groups is self._label_groups else (groups, flat)       # the full prebuilt lists are the default arguments

        chunks = chunk_text(
            text,
            max_chars=self._config.gliner_max_chunk_chars,
            overlap_chars=self._config.gliner_chunk_overlap_chars,
        )

        sem = self._semaphore()

        async def _run_chunk(idx: int, chunk_str: str, off: int) -> list[DetectedSpan]:
            async with sem:
                try:
                    return await asyncio.to_thread(self._predict_chunk, chunk_str, off, *extra)
                except Exception as exc:
                    # A chunk with no detections would leave its PII unmasked (BM-039).
                    log.error("ner_chunk_failed", chunk=idx + 1, error=str(exc))
                    raise LayerFailureError(f"NER chunk {idx + 1} failed") from exc

        chunk_results = await asyncio.gather(*[
            _run_chunk(i, ct, off) for i, (ct, off) in enumerate(chunks)
        ])
        all_spans = [s for result in chunk_results for s in result]

        # Deduplicate — keep highest confidence per (start, end, entity_id)
        seen: dict[tuple[int, int, str], DetectedSpan] = {}
        for span in all_spans:
            key = (span.start, span.end, span.entity_id)
            if key not in seen or seen[key].confidence < span.confidence:
                seen[key] = span

        return list(seen.values())
