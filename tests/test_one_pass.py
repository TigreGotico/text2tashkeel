"""One NFD pass for each call, one cached class tuple, and one session for each model."""
import unicodedata

import pytest

from text2tashkeel import Diacritizer, _hub, _registry
from text2tashkeel._registry import build_backend

TEXT = "ذهب الولد إلى المدرسة é"


@pytest.fixture
def fresh_models():
    _registry._build.cache_clear()
    yield
    _registry._build.cache_clear()


@pytest.mark.parametrize("model", ["rawi-v2-int8", "rawi-v3-int8", "rawi-ensemble"])
@pytest.mark.parametrize("flags", [{}, {"allow_restoration": True}, {"respect_existing": False,
                                                                       "preserve_orthography": False}])
def test_one_call_normalizes_to_nfd_once(monkeypatch, model, flags):
    d = Diacritizer(model, **flags)
    d.diacritize("كتب")
    forms = []
    real = unicodedata.normalize
    monkeypatch.setattr(unicodedata, "normalize", lambda f, s: forms.append(f) or real(f, s))
    d.diacritize(TEXT)
    assert forms.count("NFD") == 1


@pytest.mark.parametrize("model", ["rawi-v2-int8", "rawi-v3-int8", "rawi-ensemble"])
def test_classes_is_one_immutable_tuple(model):
    backend = build_backend(model)
    assert isinstance(backend.classes, tuple) and len(backend.classes) == 75
    assert backend.classes is backend.classes


def test_logits_still_returns_a_list_of_classes():
    _, _, classes = Diacritizer("rawi-v2-int8").logits("كتب")
    assert isinstance(classes, list) and len(classes) == 75


@pytest.mark.parametrize("model", ["rawi-v2-int8", "rawi-v3-int8", "rawi-ensemble"])
def test_two_constrained_diacritizers_load_the_model_once(monkeypatch, fresh_models, model):
    loads = []
    real = _hub._session
    monkeypatch.setattr(_hub, "_session", lambda *a: loads.append(a[0]) or real(*a))
    a = Diacritizer(model, allow_restoration=True)
    b = Diacritizer(model, allow_restoration=True)
    c = Diacritizer(model, respect_existing=False)
    d = Diacritizer(model)
    assert len(loads) == 1
    assert a.backend.sess is b.backend.sess is c.backend.sess is d.backend.sess
    assert a.backend.allow_restoration and b.backend.allow_restoration
    assert not c.backend.respect_existing and not d.backend.allow_restoration


def test_a_constrained_copy_does_not_change_the_shared_backend(fresh_models):
    shared = build_backend("rawi-v2-int8")
    build_backend("rawi-v2-int8", allow_restoration=True, respect_existing=False)
    assert (shared.preserve_orthography, shared.respect_existing, shared.allow_restoration) == (
        True, True, False)
