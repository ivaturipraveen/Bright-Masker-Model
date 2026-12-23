"""The design rules, with a fake model (no weights needed): pytest"""
import asyncio
import random
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as api
from dataclasses import replace

from masker.config import ConfigError, load_config
from masker.merge import merge
from masker.model import Model, chunk_text
from masker.pipeline import Pipeline
from masker.text import read
from masker.types import MaskingFailed, Span

CONFIG = load_config(env={})


class FakeGliner:
    """Answers {value: (entity id, score)} for the labels it is asked for; a value may list several answers."""

    def __init__(self, answers=None, fail=False):
        self.answers, self.fail, self.asked = answers or {}, fail, set()

    def predict_entities(self, text, labels, threshold):
        if self.fail:
            raise RuntimeError("no memory")
        self.asked |= set(labels)
        out = []
        for value, found in self.answers.items():
            for eid, score in found if isinstance(found, list) else [found]:
                label, at = CONFIG.entities[eid].gliner_label, text.find(value)
                if at >= 0 and label in labels and score >= threshold:
                    out.append({"start": at, "end": at + len(value), "text": value, "label": label, "score": score})
        return out


def pipe(answers=None, **kw):
    return Pipeline(CONFIG, Model(CONFIG, gliner=FakeGliner(answers, **kw)))


def mask(text, answers=None, selected=None):
    return asyncio.run(pipe(answers).process(text, selected and frozenset(selected))).masked_text


def span(text, value, eid, source="ner", score=0.9):
    a = text.index(value)
    return Span(a, a + len(value), value, eid, score, source)


def test_regex_and_model_values_are_masked_and_numbered_in_text_order():
    text = "Olivia Martin paid with 4111 1111 1111 1111. Mail olivia@example.com, cc bob@example.com, olivia@example.com"
    out = mask(text, {"Olivia Martin": ("person_name", 0.9)})
    assert out == "{PERSON:1} paid with {CARD_NUMBER:1}. Mail {EMAIL:1}, cc {EMAIL:2}, {EMAIL:1}"


def test_a_regex_value_that_fails_its_checksum_is_dropped():
    assert "4111 1111 1111 1112" in mask("card number 4111 1111 1111 1112")


def test_a_model_value_that_fails_its_check_gets_its_next_best_label():
    answers = {"415 555 0132": [("imei", 0.9), ("phone_number", 0.6)]}
    assert mask("call 415 555 0132 now", answers) == "call {PHONE_NUMBER:1} now"


def test_a_model_value_that_fails_its_check_and_gets_no_other_label_is_still_masked():
    token = CONFIG.fallback_entity.token
    assert mask("ref 415 555 0132 now", {"415 555 0132": ("imei", 0.9)}) == f"ref {{{token}:1}} now"


def test_other_mentions_of_a_found_value_are_masked_whole_words_only():
    assert mask("Ann Lee met Bob. Ann Lee left. Ann Leeds stayed.", {"Ann Lee": ("person_name", 0.9)}) == \
        "{PERSON:1} met Bob. {PERSON:1} left. Ann Leeds stayed."


def test_a_title_stays_readable():
    assert mask("Dr. Ann Lee", {"Dr. Ann Lee": ("person_name", 0.9)}) == "Dr. {PERSON:1}"


def test_merge_does_not_depend_on_the_order_of_the_spans():
    text = "Send 4111 1111 1111 1111 to Ann Lee of Lee Holdings"
    spans = [span(text, "4111 1111 1111 1111", "credit_card_number", "pattern", 1.0), span(text, "4111 1111", "phone_number"),
             span(text, "Ann Lee", "person_name"), span(text, "Ann Lee of Lee Holdings", "organization_name", score=0.8),
             span(text, "Lee Holdings", "organization_name", score=0.8)]
    first = merge(spans, CONFIG.entities, text, (50, 20))
    for seed in range(20):
        random.Random(seed).shuffle(spans)
        assert merge(spans, CONFIG.entities, text, (50, 20)) == first
    assert [s.text for s in first[0]] == ["4111 1111 1111 1111", "Ann Lee", "Lee Holdings"] or first[1]


def test_only_the_requested_kinds_are_looked_for():
    text, answers = "Ann Lee, ann@example.com", {"Ann Lee": ("person_name", 0.9)}
    assert mask(text, answers, ["email_address"]) == "Ann Lee, {EMAIL:1}"


def test_first_and_last_name_are_asked_only_on_request():
    p = pipe()
    asyncio.run(p.process("hello"))
    assert CONFIG.entities["first_name"].gliner_label not in p._model._gliner.asked
    asyncio.run(p.process("hello", frozenset(["first_name"])))
    assert CONFIG.entities["first_name"].gliner_label in p._model._gliner.asked


def test_a_failing_model_fails_the_request():
    with pytest.raises(MaskingFailed):
        asyncio.run(pipe(fail=True).process("Ann Lee"))


def test_self_check_fails_when_a_proven_value_is_left():
    with pytest.raises(MaskingFailed):
        pipe()._self_check("mail ann@example.com", [], CONFIG.asked(None))


def test_many_requests_at_once_give_the_same_answers_as_one_at_a_time():
    p, texts = pipe({"Ann Lee": ("person_name", 0.9)}), [f"Ann Lee wrote to u{i}@example.com" for i in range(40)]

    async def together():
        return [r.masked_text for r in await asyncio.gather(*[p.process(t) for t in texts])]

    assert asyncio.run(together()) == [mask(t, {"Ann Lee": ("person_name", 0.9)}) for t in texts]


def test_chunks_cover_the_text():
    text = "word " * 1000
    for piece, at in chunk_text(text, 1200, 100):
        assert text[at:at + len(piece)] == piece
    assert at + len(piece) == len(text)


@pytest.mark.parametrize("raw, expected", [
    ("**Name:**  Ann\u00a0Lee,\r\n\r\n\r\n\r\nbye", "**Name:**  {PERSON:1},\r\n\r\n\r\n\r\nbye"),
    ("<p>Ann&nbsp;Lee</p>", "<p>{PERSON:1}</p>"),
    ("  # Ann  Lee\n> `Ann Lee`  \n", "  # {PERSON:1}\n> `{PERSON:1}`  \n"),
    ("[write](mailto:ann@example.com) <img alt='Ann Lee'>", "[write](mailto:{EMAIL:1}) <img alt='{PERSON:1}'>"),
])
def test_masking_is_done_on_the_original_text(raw, expected):
    r = asyncio.run(pipe({"Ann Lee": ("person_name", 0.9)}).process(raw))
    assert r.masked_text == expected
    assert all(raw[s.start:s.end] == s.text for s in r.spans)


def test_reading_removes_decoration_only_and_maps_every_character():
    rng = random.Random(1)
    for _ in range(500):
        raw = "".join(rng.choice(["a", "B7", " ", "\t", "\n", "\r\n", "*", "**", "_", "__", "`", "#", ">", "-", "&amp;", "\u2014", "\u200b", "e\u0301", "[x](y)", "<b>"]) for _ in range(30))
        r = read(raw)
        assert len(r.text) == len(r.starts) == len(r.ends) and r.starts == sorted(r.starts)
        assert [c for c in r.text if c.isalnum()] == [c for c in read(raw.replace("*", "").replace("_", "").replace("`", "")).text if c.isalnum()]


def test_urchade_is_asked_its_own_105_kinds_and_person():
    c = load_config(env={"MODEL": "urchade"})
    gliner = FakeGliner({"Ann Lee": ("person_name", 0.9)})
    r = asyncio.run(Pipeline(c, Model(c, gliner=gliner)).process("Ann Lee"))
    assert r.masked_text == "{PERSON:1}" and len(gliner.asked) == 105


def test_a_missing_model_folder_stops_the_start():
    with pytest.raises(ConfigError):
        Model(replace(CONFIG, model=replace(CONFIG.model, path="/nowhere")))


@pytest.fixture
def client():
    api.app.state.config = replace(CONFIG, service=replace(CONFIG.service, max_text_chars=50, max_inflight=1, deadline_sec=0.2))
    api.app.state.pipeline, api.app.state.inflight = pipe({"Ann Lee": ("person_name", 0.9)}), 0
    return TestClient(api.app)         # no "with": the start-up that loads the weights is skipped


def test_api_masks_and_gives_positions(client):
    body = client.post("/mask", json={"text": "Hi Ann Lee"}).json()
    assert body["masked_text"] == "Hi {PERSON:1}" and (body["spans"][0]["start"], body["spans"][0]["end"]) == (3, 10)


def test_api_gate(client):
    post = lambda **body: client.post("/mask", json=body).status_code
    assert (post(text=" "), post(text="x" * 51), post(text="x", entity_ids=["nope"]), post()) == (422, 422, 422, 422)
    client.app.state.inflight = 1
    assert post(text="x") == 429


def test_api_never_returns_text_after_a_failure_or_a_timeout(client):
    client.app.state.pipeline = pipe(fail=True)
    failed = client.post("/mask", json={"text": "Ann Lee"})
    client.app.state.pipeline = SimpleNamespace(process=lambda *a: asyncio.sleep(5))
    late = client.post("/mask", json={"text": "Ann Lee"})
    assert failed.status_code == late.status_code == 503 and "Ann" not in failed.text + late.text


def test_entities_and_health_describe_the_running_model(client):
    body, health = client.get("/entities").json(), client.get("/health").json()
    assert len(body["entities"]) == health["entities"] == 141 and health["model"] == "nvidia"
    assert sum("regex" in e["found_by"] for e in body["entities"]) == 17
    assert all(e["category"] for e in body["entities"]) and client.get("/").status_code == 200


def test_every_checked_or_proven_entity_is_complete():
    for e in CONFIG.entities.values():
        assert e.token == e.token.upper() and " " not in e.token and e.policy
        assert bool(e.patterns) >= bool(e.check)            # a check without a regex would never confirm anything on its own


@pytest.mark.parametrize("env, message", [({"MODEL": "other"}, "model 'other'"), ({"MAX_INFLIGHT": "many"}, "MAX_INFLIGHT")])
def test_a_wrong_setting_stops_the_start(env, message):
    with pytest.raises(ConfigError, match=message):
        load_config(env=env)


def test_a_wrong_entity_stops_the_start(tmp_path):
    bad = tmp_path / "config.yaml"
    bad.write_text((api.STATIC.parent / "config.yaml").read_text(encoding="utf-8").replace("check: luhn", "check: lhun", 1), encoding="utf-8")
    with pytest.raises(ConfigError, match="credit_card_number.*lhun"):
        load_config(bad, env={})


@pytest.mark.parametrize("hostile", ["a", "1", " ", "1 ", "a.", "a@", "a-", "A1", "http://", "-----BEGIN ", "=", "/", "key: ", "eyJ", ":", "1.1."])
def test_the_regexes_take_linear_time(hostile):
    text = hostile * (20_000 // len(hostile))
    t0 = time.perf_counter()
    for e in CONFIG.entities.values():
        for rx in e.patterns:
            sum(1 for _ in rx.finditer(text))
    assert time.perf_counter() - t0 < 5


def test_a_card_holder_label_needs_a_card_word_nearby():
    answers = {"Ann Lee": ("card_holder_name", 0.9)}
    assert mask("Ann Lee called", answers) == "{PERSON:1} called"
    assert mask("Visa card of Ann Lee", answers) == f"Visa card of {{{CONFIG.entities['card_holder_name'].token}:1}}"


def test_everything_outside_the_found_values_is_returned_unchanged():
    raw = "\u201cHi\u201d\u2014 **a**\r\n\tAnn Lee  & <i>co</i> \u2026 "
    assert mask(raw, {"Ann Lee": ("person_name", 0.9)}) == raw.replace("Ann Lee", "{PERSON:1}")
