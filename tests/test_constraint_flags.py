"""A constraint flag the model cannot honour raises; it is never dropped.

bilstm and libtashkeel decode without the orthography constraints.
"""
import pytest

from text2tashkeel import Diacritizer
from text2tashkeel._registry import build_backend

IGNORING = ["bilstm", "libtashkeel"]
HONOURING = ["rawi-ensemble", "rawi-v2-int8", "rawi-v3-int8"]


@pytest.mark.parametrize("model", IGNORING)
@pytest.mark.parametrize("flag", ["preserve_orthography", "respect_existing", "allow_restoration"])
@pytest.mark.parametrize("value", [True, False])
def test_flag_on_a_model_that_ignores_it_raises(model, flag, value):
    with pytest.raises(ValueError, match=flag):
        Diacritizer(model, **{flag: value})
    with pytest.raises(ValueError, match=flag):
        build_backend(model, **{flag: value})


@pytest.mark.parametrize("model", IGNORING)
def test_model_without_flags_still_builds(model):
    assert Diacritizer(model).diacritize("") == ""


@pytest.mark.parametrize("model", HONOURING)
def test_flag_on_a_model_that_honours_it_is_applied(model):
    # The source spells a madda and a human's kasra; both are kept.
    d = Diacritizer(model, preserve_orthography=True, respect_existing=True)
    assert d.diacritize("آبد").startswith("آ")
    assert d.diacritize("كِتاب").startswith("كِ")


def test_allowed_class_wins_when_its_logit_is_minus_infinity():
    import numpy as np
    from text2tashkeel._rawi import _nfd
    from text2tashkeel.orthography import allowed_classes, source_marks

    backend = build_backend("rawi-v2-int8", preserve_orthography=True, respect_existing=False)
    text = "ؤئء"
    bare, marks = source_marks(text, _nfd)
    logits = np.full((len(bare), len(backend.classes)), -np.inf, dtype=np.float32)
    logits[:, 0] = 0.0
    out = backend._constrained_argmax(_nfd(text), logits)
    for cls, here in zip(out, marks):
        assert cls in allowed_classes(backend.classes, here, False)
