"""BM-174: a bounded repeat must never cut a long secret that the unbounded pattern masked in full (review 15 Dec, R1).
Real shapes: opaque bearer token, AWS session token, JWT with an e-mail inside, very long URL, PEM key body. Merged config
(main + NVIDIA extra) as the second model loads it."""
import base64
import random
import tempfile
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from config import DEFAULT_ENTITIES_CONFIG, REPO_ROOT, AppConfig
from pipeline.pattern_layer import PatternLayer
from second_model import merged_entities_file


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None
    with tempfile.TemporaryDirectory() as d:
        path = merged_entities_file(DEFAULT_ENTITIES_CONFIG, REPO_ROOT / "entities_extra_nvidia.yaml", Path(d))
        return PatternLayer(AppConfig(entities_config_path=path))


def _b64(n, seed=11):
    rnd = random.Random(seed)
    return base64.b64encode(bytes(rnd.getrandbits(8) for _ in range(n))).decode()


def uncovered(layer, prefix, value, suffix="\n"):
    text = prefix + value + suffix
    a, b = len(prefix), len(prefix) + len(value)
    cov = set()
    for s in layer._run_custom_patterns(text):
        cov.update(range(max(s.start, a), min(s.end, b)))
    return (b - a) - len(cov)


def _jwt():
    part = lambda s: base64.urlsafe_b64encode(s.encode()).decode().rstrip("=")
    payload = part('{"email":"jane.doe@example.org","name":"Jane Doe","pad":"' + "x" * 5000 + '"}')
    return part('{"alg":"HS256"}') + "." + payload + "." + _b64(32).replace("+", "-").replace("/", "_").rstrip("=")


CASES = {
    "bearer_600": ("Authorization: Bearer ", _b64(450).rstrip("=")),
    "aws_session_813": ("aws_session_token = ", "FwoGZXIvYXdzE" + _b64(600).rstrip("=")),
    "bearer_jwt_7k": ("Authorization: Bearer ", _jwt()),
    "access_token_600": ("access_token=", _b64(450).rstrip("=")),
    "url_over_4096": ("see https://example.com/q?", "a=" + "b" * 4300 + "&patient=JaneDoe&dob=1980-01-02"),
    "pem_over_256": ("key:\n-----BEGIN RSA PRIVATE KEY-----\n", "\n".join(_b64(48, i) for i in range(50)) + "\n-----END RSA PRIVATE KEY-----"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_long_secret_is_masked_in_full(layer, name):
    prefix, value = CASES[name]
    assert uncovered(layer, prefix, value) == 0, f"{name}: {uncovered(layer, prefix, value)} of {len(value)} chars left visible"


def test_a_value_at_its_bound_is_reported_loudly_never_silently(layer):
    """The safety net: a captured value as long as the entity's max_value_chars may have been cut -> ERROR log + /health counter."""
    cap = layer._config.entities_by_id["access_token"].max_value_chars
    before = PatternLayer.bound_hit_total
    with capture_logs() as logs:
        layer._run_custom_patterns("access_token=" + "A1" * (cap // 2 + 10))
    hits = [l for l in logs if l["event"] == "value_at_bound"]
    assert hits and hits[0]["log_level"] == "error" and hits[0]["entity_id"] == "access_token" and "pattern_index" in hits[0]
    assert PatternLayer.bound_hit_total > before


def test_an_ordinary_value_does_not_trigger_the_bound_alarm(layer):
    before = PatternLayer.bound_hit_total
    layer._run_custom_patterns("access_token=" + "A1" * 20)
    assert PatternLayer.bound_hit_total == before


def test_card_last4_stays_fast_on_a_star_run_family(layer):
    """BM-176 (review R3): `"*"*255+" "` took 6-14 s per 20,000 chars (50 s per 100,000) with the first rewrite."""
    import time
    text = ("*" * 255 + " ") * 80
    t0 = time.perf_counter()
    layer._run_custom_patterns(text)
    assert time.perf_counter() - t0 < 2.0


def test_card_last4_still_finds_the_last_four_digits(layer):
    text = "Visa **** **** **** 4321 on file"
    assert [s.text for s in layer._run_custom_patterns(text) if s.entity_id == "card_last4"] == ["4321"]


def test_the_alarm_fires_below_the_entity_cap_when_the_pattern_itself_is_bounded(layer):
    """R2-4: password patterns cut the value at 128 while the entity cap is 256: the alarm compared with 256 and never fired."""
    before = PatternLayer.bound_hit_total
    with capture_logs() as logs:
        layer._run_custom_patterns("password: " + "x" * 300)
    assert PatternLayer.bound_hit_total > before and any(l["event"] == "value_at_bound" for l in logs)


def test_a_value_that_simply_ends_at_the_pattern_bound_is_not_an_alarm(layer):
    before = PatternLayer.bound_hit_total
    layer._run_custom_patterns("password: " + "x" * 128 + " and more")
    assert PatternLayer.bound_hit_total == before


def test_a_pem_body_without_an_end_line_is_masked(layer):
    """R2-5: private_key#1 masked only the BEGIN line when END was missing (truncated paste)."""
    body = "\n".join(_b64(48, i) for i in range(40))
    assert uncovered(layer, "key:\n-----BEGIN RSA PRIVATE KEY-----\n", body, suffix="\n\nthanks") == 0
