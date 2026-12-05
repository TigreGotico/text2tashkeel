"""bilstm runs a long input in windows cut after white space."""
import re
import unicodedata
from pathlib import Path

import pytest

from text2tashkeel import Diacritizer
from text2tashkeel._baselines import _windows

ARABIC_MARKS = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}
WINDOW = 400
MAX_DIFF = 12             # of 583 characters; the measured counts are 3 (bilstm) and 9 (bilstm-int8)
SENTENCE = "ذهب الولد إلى المدرسة في الصباح الباكر وقرأ كتابا جميلا عن تاريخ العرب"


def strip(text):
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in ARABIC_MARKS)


CLARTTS = Path(__file__).parent.parent / "benchmarks" / "data" / "clartts-test.txt"
LONG = " ".join(strip(line) for line in CLARTTS.read_text("utf-8").splitlines()[:12])


@pytest.fixture(scope="module", params=["bilstm", "bilstm-int8"])
def backend(request):
    return Diacritizer(request.param).backend


def test_core_ignores_text_beyond_its_context(backend):
    # Two starts with the same white space give the same cores, and a core that
    # starts one context after the start never sees it.
    first = "قرأ الطالب الدرس " * 6
    other = re.sub(r"\S", "ب", first)
    _, a = backend._predict(first + LONG)
    _, b = backend._predict(other + LONG)
    keep = len(first) + backend._CORE + backend._CONTEXT
    assert (a[keep:] == b[keep:]).all()


def test_core_reads_the_context_before_it(backend):
    # Other letters in the 60 characters before the second core change that core.
    start, end = list(_windows(LONG, backend._CORE))[1]
    other = LONG[:start - 60] + re.sub(r"\S", "ب", LONG[start - 60:start]) + LONG[start:]
    _, a = backend._predict(LONG)
    _, b = backend._predict(other)
    assert (a[start:end] != b[start:end]).any()


def test_long_sentence_close_to_one_run(backend):
    text = LONG
    _, windowed = backend._predict(text)
    backend._WINDOW = 10**6
    try:
        _, whole = backend._predict(text)
    finally:
        del backend._WINDOW
    assert len(text) > WINDOW
    assert (windowed != whole).sum() <= MAX_DIFF


def test_word_longer_than_window_keeps_each_character(backend):
    text = "كتب" * 500
    assert strip(backend.diacritize(text)) == text


def test_long_input_keeps_each_character(backend):
    text = ("قرأت 3 كتب 📚 today!  " + SENTENCE + "\n\n") * 40
    assert len(text) > 3000
    assert strip(backend.diacritize(text)) == unicodedata.normalize("NFC", text)
