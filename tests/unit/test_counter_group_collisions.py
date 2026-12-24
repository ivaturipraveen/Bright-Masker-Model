"""Two different values must never get the same mask token.

Entities that render the same label (for example three kinds of date all shown
as DATE) must share one counter, otherwise two different dates both become
{DATE:1} and the original cannot be restored.
"""
import collections

import pytest

from config import AppConfig, Config
from strategies.masking_strategies import restyle


@pytest.mark.parametrize("profile", ["default", "nvidia"])
def test_entities_with_the_same_token_share_one_counter(profile):
    cfg = AppConfig() if profile == "default" else AppConfig(settings=Config(model_profile=profile))
    counters_by_token = collections.defaultdict(set)
    for entity in cfg.entities_by_id.values():
        if entity.enabled:
            token = restyle(entity.masking.format, cfg.mask_token_style)
            counters_by_token[token].add(entity.counter_group or entity.id)
    clashes = {t: sorted(c) for t, c in counters_by_token.items() if len(c) > 1}
    assert not clashes, f"same token, separate counters: {clashes}"
