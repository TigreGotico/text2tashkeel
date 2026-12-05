"""bilstm runs a long input in windows cut after white space."""
import unicodedata

import pytest

from text2tashkeel import Diacritizer

ARABIC_MARKS = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}
WINDOW = 400
SENTENCE = "ذهب الولد إلى المدرسة في الصباح الباكر وقرأ كتابا جميلا عن تاريخ العرب"


def strip(text):
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in ARABIC_MARKS)


@pytest.fixture(scope="module", params=["bilstm", "bilstm-int8"])
def backend(request):
    return Diacritizer(request.param).backend


def test_second_window_matches_its_text_alone(backend):
    first = (SENTENCE + " ") * 5                 # 355 characters
    second = "كتب" * 20 + " " + (SENTENCE + "\n") * 4
    assert len(first) <= WINDOW < len(first) + 60 and len(second) <= WINDOW
    out = backend.diacritize(first + second)
    head = backend.diacritize(first)
    assert out.startswith(head)
    assert out[len(head):] == backend.diacritize(second)


def test_word_longer_than_window_keeps_each_character(backend):
    text = "كتب" * 500
    assert strip(backend.diacritize(text)) == text


def test_long_input_keeps_each_character(backend):
    text = ("قرأت 3 كتب 📚 today!  " + SENTENCE + "\n\n") * 40
    assert len(text) > 3000
    assert strip(backend.diacritize(text)) == unicodedata.normalize("NFC", text)
