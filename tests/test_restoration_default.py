"""The default call keeps every letter; allow_restoration=True gives the old default."""
import inspect
import unicodedata

import pytest

import text2tashkeel
from text2tashkeel import EXTERNAL, UNCONSTRAINED, Diacritizer, available_models
from text2tashkeel._registry import build_backend

ARABIC_MARKS = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}


def letters(text):
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in ARABIC_MARKS)


# (model, input, output of the default call before allow_restoration was off).
# Each output changes a letter of its input.
DEV_DEFAULT = [
    ('rawi-ensemble', 'او ام ،', 'أَوْ أُمٍّ ،'),
    ('rawi-ensemble', 'وان رضي .', 'وَإِنْ رَضِيَ .'),
    ('rawi-ensemble', 'عن اشعث .', 'عَنْ أَشْعَثَ .'),
    ('rawi-ensemble', 'او معصفر .', 'أَوْ مُعَصْفَرٌ .'),
    ('rawi-ensemble', 'او البدل ،', 'أَوْ البَدَلِ ،'),
    ('rawi-ensemble', 'او يختلف ،', 'أَوْ يَخْتَلِفُ ،'),
    ('rawi-ensemble', 'انه غريب .', 'إنَّهُ غَرِيبٌ .'),
    ('rawi-ensemble', 'وانما هو :', 'وَإِنَّمَا هُوَ :'),
    ('rawi-ensemble', 'فقرا سعد :', 'فَقَرَأَ سَعْدٌ :'),
    ('rawi-ensemble', 'ومونته اي :', 'وَمُؤْنَتُهُ أَيْ :'),
]


def test_allow_restoration_is_off_by_default():
    for fn in (Diacritizer.__init__, build_backend):
        assert inspect.signature(fn).parameters["allow_restoration"].default is None
    assert Diacritizer()._load().allow_restoration is False
    assert build_backend("rawi-v2-int8").allow_restoration is False


def test_default_call_keeps_the_letters():
    out = Diacritizer("rawi-v2-int8").diacritize("كِتاب")
    assert letters(out) == "كتاب"
    assert out.startswith("كِ")


@pytest.mark.parametrize("model,text,old", DEV_DEFAULT)
def test_default_keeps_letters_and_restoration_gives_old_output(model, text, old):
    assert letters(old) != text
    assert letters(Diacritizer(model).diacritize(text)) == text
    assert Diacritizer(model, allow_restoration=True).diacritize(text) == old


def test_unconstrained_is_exported_and_registered():
    assert "UNCONSTRAINED" in text2tashkeel.__all__
    assert UNCONSTRAINED <= set(available_models())


@pytest.mark.parametrize("model", [m for m in available_models() if m not in EXTERNAL])
def test_each_model_is_unconstrained_or_takes_the_flags(model):
    if model in UNCONSTRAINED:
        with pytest.raises(ValueError, match="allow_restoration"):
            build_backend(model, allow_restoration=False)
    else:
        assert build_backend(model, allow_restoration=True).allow_restoration is True
