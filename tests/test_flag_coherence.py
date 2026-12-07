"""Constraint flag combinations on a constrained model, and the error text."""
import itertools

import pytest

from text2tashkeel import UNCONSTRAINED, Diacritizer, available_models
from text2tashkeel._registry import build_backend

COMBOS = list(itertools.product([True, False], repeat=3))


@pytest.mark.parametrize("preserve,respect,restore", COMBOS)
def test_flag_combination(preserve, respect, restore):
    kwargs = dict(preserve_orthography=preserve, respect_existing=respect,
                  allow_restoration=restore)
    if restore and not preserve:
        with pytest.raises(ValueError, match="allow_restoration=True needs preserve_orthography"):
            Diacritizer("rawi-v2-int8", **kwargs)
    else:
        assert Diacritizer("rawi-v2-int8", **kwargs).diacritize("") == ""


def test_error_names_exactly_the_constrained_models():
    with pytest.raises(ValueError) as e:
        build_backend("bilstm", allow_restoration=True)
    listed = str(e.value).split("decodes with them: ")[1].split(", ")
    assert sorted(listed) == sorted(
        ["rawi-ensemble", "rawi-v2", "rawi-v2-int8", "rawi-v3-int8", "rawi-fasih"])
    assert set(listed) == set(available_models()) - UNCONSTRAINED
