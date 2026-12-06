"""Each model keeps each character of the input; it only adds Arabic marks."""
import unicodedata

import pytest

from text2tashkeel import EXTERNAL, Diacritizer, available_models

ARABIC_MARKS = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}
SLOW = {"catt-ed-int8"}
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


# TigreGotico/text2tashkeel#53: rawi-v3 wrote a hamza on the madda alef.
def test_rawi_v3_keeps_a_madda():
    assert strip(Diacritizer("rawi-v3-int8").diacritize("آمن")) == "آمن"


def test_rawi_v3_keeps_a_written_vowel():
    # The model alone gives كَتَابِ; the written kasra stays.
    assert Diacritizer("rawi-v3-int8").diacritize("كِتاب").startswith("كِ")
    assert Diacritizer("rawi-v3-int8", respect_existing=False).diacritize("كِتاب").startswith("كَ")


@pytest.mark.parametrize("text, restored", [("امام", "أَمَامَ"), ("الى", "إِلَى")])
def test_rawi_v3_restores_a_hamza_only_when_allowed(text, restored):
    assert Diacritizer("rawi-v3-int8", allow_restoration=True).diacritize(text) == restored
    assert strip(Diacritizer("rawi-v3-int8", allow_restoration=False).diacritize(text)) == text


HARAKAT = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}


# TigreGotico/text2tashkeel#58: no class spells the predicted vowel plus this hamza.
def test_default_model_keeps_a_written_hamza():
    text = "قال له مهنئا بولد"
    out = unicodedata.normalize("NFC", Diacritizer().diacritize(text))
    assert "".join(c for c in out if c not in HARAKAT) == text


HAMZA_DROPS = {"أ": "ا", "إ": "ا", "ئ": "ي", "ؤ": "و"}


def test_default_model_keeps_every_written_hamza_on_500_sentences():
    """Random hamza letters are spelled bare; the model keeps each letter as written."""
    import random
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from sets import load
    try:
        _, sentences = load("ours-test-sample")
    except OSError as e:
        pytest.skip(f"ours-test-sample is not reachable: {e}")
    rng = random.Random(58)
    d = Diacritizer("rawi-ensemble")
    for sentence in sentences[:500]:
        text = "".join(HAMZA_DROPS.get(c, c) if rng.random() < 0.3 else c
                       for c in strip(sentence))
        assert strip(d.diacritize(text)) == text


@pytest.mark.parametrize("text, kept", [("قرأ", "أ"), ("مبدأ", "أ")])
def test_rawi_v3_keeps_a_hamza_where_its_gate_is_closed(text, kept):
    out = Diacritizer("rawi-v3-int8").diacritize(text)
    assert strip(out) == text and kept in out


def test_rawi_v3_has_no_logits_or_decode():
    d = Diacritizer("rawi-v3-int8")
    with pytest.raises(NotImplementedError, match="rawi-v3-int8"):
        d.logits("كتب")
    with pytest.raises(NotImplementedError, match="rawi-v3-int8"):
        d.decode("كتب", [1, 1, 1])
