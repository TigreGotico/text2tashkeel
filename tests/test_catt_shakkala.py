"""CATT and Shakkala: the behaviour that differs from the rawi models."""
import pytest

from text2tashkeel import Diacritizer

MARKS = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}


def strip(text):
    return "".join(c for c in text if c not in MARKS)


@pytest.mark.parametrize("model", ["catt", "catt-int8", "catt-ed", "catt-ed-int8"])
def test_catt_keeps_the_characters_that_are_not_arabic(model):
    out = Diacritizer(model).diacritize("OK? نعم.")
    assert out.startswith("OK? ") and out.endswith(".")
    assert strip(out) == "OK? نعم."
    assert any(c in MARKS for c in out)


HOSTILE = [
    "نعم،لا؛ هل؟",            # Arabic punctuation
    "برمجة ABC٣٤٥",            # Arabic-Indic digits
    "ذهب\nالولد",              # newline
    "ذهب\u00a0الولد",          # no-break space
    "العـــلم نور",             # tatweel
    "این کتاب گچ پ",           # Persian letters
    "ﻻ إله",                   # lam-alef ligature
    "ٱلعلم نور",               # alef wasla
    "بسم الله 😀 الرحمن",
    "abc 123",
    "   ",
    "",
]


@pytest.mark.parametrize("model", ["catt", "catt-int8", "catt-ed", "catt-ed-int8"])
@pytest.mark.parametrize("text", HOSTILE)
def test_catt_returns_each_character_of_the_input(model, text):
    assert strip(Diacritizer(model).diacritize(text)) == text


@pytest.mark.parametrize("model,repeats", [("catt", 100), ("catt-int8", 100), ("catt-ed-int8", 20)])
def test_catt_marks_an_input_longer_than_one_model_call(model, repeats):
    text = "ذهب الولد إلى المدرسة " * repeats
    out = Diacritizer(model).diacritize(text)
    assert strip(out) == text
    # the last word has marks, so the last part of the input reached the model
    assert any(c in MARKS for c in out[-12:])


def test_catt_splits_one_word_longer_than_one_model_call():
    text = "ب" * 1500
    out = Diacritizer("catt-int8").diacritize(text)
    assert strip(out) == text
    assert any(c in MARKS for c in out[-5:])


@pytest.mark.parametrize("model", ["catt", "catt-int8", "shakkala", "shakkala-int8"])
def test_known_sentence(model):
    assert Diacritizer(model).diacritize("العلم نور والجهل ظلام") == "الْعِلْمُ نُورٌ وَالْجَهْلُ ظَلَامٌ"


@pytest.mark.parametrize("model", ["shakkala", "shakkala-int8"])
def test_shakkala_returns_the_text_after_315_characters_with_no_marks(model):
    text = "ذهب الولد إلى المدرسة " * 20
    assert len(text) > 315
    out = Diacritizer(model).diacritize(text)
    assert strip(out) == text
    head, tail = out[:-(len(text) - 315)], out[-(len(text) - 315):]
    assert tail == text[315:]
    assert any(c in MARKS for c in head)


@pytest.mark.parametrize("model", ["catt-int8", "catt-ed-int8", "shakkala-int8"])
def test_constraint_flag_raises(model):
    with pytest.raises(ValueError, match="respect_existing"):
        Diacritizer(model, respect_existing=True)
