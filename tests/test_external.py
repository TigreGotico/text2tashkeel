"""The third-party models that download on first use: rawi-fasih and barq."""
import hashlib
import io
import platform
import sys
import unicodedata
from pathlib import Path

import pytest

from text2tashkeel import BUNDLED, Diacritizer, _external, available_models

SENTENCE = "ذهب الولد إلى المدرسة"
MARKS = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}


def _bare(text):
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in MARKS)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return tmp_path


def _serve(monkeypatch, data):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(_external.urllib.request, "urlopen", urlopen)
    return calls


def test_fetch_checks_the_sha256_and_downloads_once(cache, monkeypatch):
    data = b"model bytes"
    source = (("owner/repo", "c" * 40), "dir/file.bin", hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(_external._FILES, "file.bin", source)
    calls = _serve(monkeypatch, data)
    path = _external.fetch("file.bin")
    assert path == str(cache / "text2tashkeel" / "cccccccccccc" / "file.bin")
    assert Path(path).read_bytes() == data
    assert _external.fetch("file.bin") == path
    assert calls == ["https://raw.githubusercontent.com/owner/repo/" + "c" * 40 + "/dir/file.bin"]


def test_fetch_refuses_a_file_with_another_sha256(cache, monkeypatch):
    monkeypatch.setitem(_external._FILES, "file.bin", (("owner/repo", "c" * 40), "file.bin", "0" * 64))
    _serve(monkeypatch, b"other bytes")
    with pytest.raises(ValueError, match="sha256"):
        _external.fetch("file.bin")
    assert not (cache / "text2tashkeel" / "cccccccccccc" / "file.bin").exists()


def test_fetch_names_the_manual_path_when_offline(cache, monkeypatch):
    def urlopen(url, timeout):
        raise OSError("no network")

    monkeypatch.setattr(_external.urllib.request, "urlopen", urlopen)
    with pytest.raises(FileNotFoundError, match="rawi_fasih.onnx"):
        _external.fetch("rawi_fasih.onnx")


def test_the_external_models_are_listed_and_not_bundled():
    assert {"rawi-fasih", "barq"} <= set(available_models())
    assert not {"rawi-fasih", "barq"} & BUNDLED
    assert not {"rawi-fasih", "barq"} & set(available_models(bundled_only=True))


def test_barq_refuses_a_platform_with_no_prebuilt_library(monkeypatch):
    monkeypatch.delenv("TEXT2TASHKEEL_BARQ_LIB", raising=False)
    monkeypatch.setattr(_external.sys, "platform", "plan9")
    with pytest.raises(OSError, match="TEXT2TASHKEEL_BARQ_LIB"):
        _external.BarqBackend()


def _download(name):
    try:
        return _external.fetch(name)
    except FileNotFoundError as e:
        pytest.skip(f"no network: {e}")


def test_rawi_fasih_marks_the_sentence():
    _download("rawi_fasih.onnx")
    out = Diacritizer("rawi-fasih").diacritize(SENTENCE + " صباحا 123 hello")
    assert out == "ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ صَبَاحًا 123 hello"


@pytest.mark.skipif((sys.platform, platform.machine()) not in _external._BARQ_LIBS,
                    reason="BARQ publishes no prebuilt library for this platform")
def test_barq_marks_the_sentence():
    _download("barq.tash")
    out = Diacritizer("barq").diacritize(SENTENCE + " 123 hello")
    assert _bare(out) == SENTENCE + " 123 hello"
    assert out.startswith("ذَهَبَ الوَلَدُ إِلَى الْمَدْرَسَةِ")
