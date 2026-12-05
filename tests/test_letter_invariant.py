"""Each model keeps each character of the input; it only adds Arabic marks."""
import unicodedata

import pytest

from text2tashkeel import EXTERNAL, Diacritizer, available_models

ARABIC_MARKS = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}
SLOW = {"catt-ed", "catt-ed-int8"}
MODELS = [m for m in available_models() if m not in EXTERNAL and m not in SLOW]
INPUTS = [
    "قرأت 3 كتب 📚 today!", "ﷲ ﷺ ﷽ ﻻ", "café قهوة", "abc 123", "ذهب\nالولد",
    "العـــلم نور", "این کتاب گچ پ", "بسم الله 😀 الرحمن", "", "   ",
]


def strip(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in ARABIC_MARKS)


def _diacritizer(model):
    # Restoration may legally add a hamza or a dagger alef; turn it off where the
    # model has the flag.
    try:
        return Diacritizer(model, allow_restoration=False)
    except ValueError:
        return Diacritizer(model)


@pytest.mark.parametrize("text", INPUTS)
@pytest.mark.parametrize("model", MODELS)
def test_output_keeps_every_character(model, text):
    assert strip(_diacritizer(model).diacritize(text)) == strip(text)


# rawi-v3 has no constraint decoder: it writes a hamza on the madda alef.
@pytest.mark.xfail(strict=True, reason="TigreGotico/text2tashkeel#53")
@pytest.mark.parametrize("model", ["rawi-v3-int8", "rawi-v2-int8+rawi-v3-int8"])
def test_rawi_v3_keeps_a_madda(model):
    assert strip(Diacritizer(model).diacritize("آمن")) == "آمن"


def test_ensemble_keeps_its_gate_on_a_symbol():
    # The gate removes marks that the value model alone writes on this sentence.
    text = "ذهب الولد إلى المدرسة 📚"
    gated = Diacritizer("bilstm-int8+rawi-int8").diacritize(text)
    alone = Diacritizer("rawi-int8").diacritize(text)
    assert alone.startswith("ذَهَبَ")
    assert gated.startswith("ذهب ") and gated.endswith(" 📚")


HARAKAT = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}


# The stitched projection keeps a class with no hamza when no class spells
# that class plus the written hamza.
@pytest.mark.xfail(strict=True, reason="TigreGotico/text2tashkeel#58")
def test_default_model_keeps_a_written_hamza():
    text = "قال له مهنئا بولد"
    out = unicodedata.normalize("NFC", Diacritizer().diacritize(text))
    assert "".join(c for c in out if c not in HARAKAT) == text
