"""Validator names in entities_config.yaml are checked against the one registry (pipeline.validators.VALIDATORS), not a second hand-typed list."""
import pytest
from pydantic import ValidationError

from config import EvidencePolicy
from pipeline.validators import VALIDATORS


@pytest.mark.parametrize("name", sorted(VALIDATORS))
def test_every_registered_validator_is_accepted_in_both_fields(name):
    ev = EvidencePolicy(validator=name, fit_validator=name)
    assert ev.validator == name and ev.fit_validator == name


@pytest.mark.parametrize("field", ["validator", "fit_validator"])
def test_unknown_validator_is_rejected_and_the_message_lists_the_known_names(field):
    with pytest.raises(ValidationError) as err:
        EvidencePolicy(**{field: "no_such_check"})
    assert "no_such_check" in str(err.value) and "luhn" in str(err.value)


def test_none_is_allowed():
    assert EvidencePolicy().validator is None and EvidencePolicy().fit_validator is None
