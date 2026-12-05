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
# An ensemble whose value model is rawi-v3 has no constraint decoder, so it
# cannot turn restoration off and writes a hamza on the Persian alef.
XFAIL = {
    (m, "این کتاب گچ پ"): "TigreGotico/text2tashkeel#53"
    for m in ("rawi-v2+rawi-v3", "rawi-v2-int8+rawi-v3-int8")
}


def strip(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in ARABIC_MARKS)


def _diacritizer(model):
    # Restoration may legally add a hamza or a dagger alef; turn it off where the
    # model has the flag.
    try:
        return Diacritizer(model, allow_restoration=False)
    except ValueError:
        return Diacritizer(model)


CASES = [
    pytest.param(m, t, marks=pytest.mark.xfail(strict=True, reason=XFAIL[(m, t)]))
    if (m, t) in XFAIL else pytest.param(m, t)
    for m in MODELS for t in INPUTS
]


@pytest.mark.parametrize("model,text", CASES)
def test_output_keeps_every_character(model, text):
    assert strip(_diacritizer(model).diacritize(text)) == strip(text)


def test_ensemble_keeps_its_gate_on_a_symbol():
    # The gate removes marks that the value model alone writes on this sentence.
    text = "ذهب الولد إلى المدرسة 📚"
    gated = Diacritizer("bilstm-int8+rawi-int8").diacritize(text)
    alone = Diacritizer("rawi-int8").diacritize(text)
    assert alone.startswith("ذَهَبَ")
    assert gated.startswith("ذهب ") and gated.endswith(" 📚")
