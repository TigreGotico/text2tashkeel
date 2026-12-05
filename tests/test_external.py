"""The third-party models that download on first use: rawi-fasih and barq."""
import hashlib
import http.client
import io
import platform
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from text2tashkeel import BUNDLED, EXTERNAL, Diacritizer, ModelDownloadError, _external, _hub, available_models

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
    with pytest.raises(_hub._DownloadFailed) as e:
        _external.fetch("file.bin")
    assert "sha256" in str(e.value.cause)
    assert not (cache / "text2tashkeel" / "cccccccccccc" / "file.bin").exists()


def test_fetch_names_the_manual_path_when_offline(cache, monkeypatch):
    def urlopen(url, timeout):
        raise OSError("no network")

    monkeypatch.setattr(_external.urllib.request, "urlopen", urlopen)
    with pytest.raises(ModelDownloadError, match="rawi_fasih.onnx") as e:
        Diacritizer("rawi-fasih").diacritize("كتب")
    assert e.value.model_id == "rawi-fasih"
    assert str(e.value.__cause__) == "no network"


def test_fetch_replaces_a_cached_file_with_another_sha256(cache, monkeypatch):
    data = b"model bytes"
    monkeypatch.setitem(_external._FILES, "file.bin",
                        (("owner/repo", "c" * 40), "file.bin", hashlib.sha256(data).hexdigest()))
    target = cache / "text2tashkeel" / "cccccccccccc" / "file.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"half a file")
    _serve(monkeypatch, data)
    assert Path(_external.fetch("file.bin")).read_bytes() == data
    assert [p.name for p in target.parent.iterdir()] == ["file.bin"]


def test_fetch_from_eight_threads_gives_each_caller_the_whole_file(cache, monkeypatch):
    data = bytes(range(256)) * 40000
    monkeypatch.setitem(_external._FILES, "file.bin",
                        (("owner/repo", "c" * 40), "file.bin", hashlib.sha256(data).hexdigest()))
    monkeypatch.setattr(_external.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(data))
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: Path(_external.fetch("file.bin")).read_bytes() == data, range(8)))
    assert got == [True] * 8


def test_a_dropped_connection_gives_the_offline_error(cache, monkeypatch):
    def urlopen(url, timeout):
        raise http.client.IncompleteRead(b"")

    monkeypatch.setattr(_external.urllib.request, "urlopen", urlopen)
    with pytest.raises(_hub._DownloadFailed, match="put the file at") as e:
        _external.fetch("barq.tash")
    assert isinstance(e.value.cause, http.client.IncompleteRead)


def test_the_external_models_are_listed_and_not_bundled():
    assert {"rawi-fasih", "barq"} == EXTERNAL
    assert EXTERNAL <= set(available_models())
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
    except _hub._DownloadFailed as e:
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


@pytest.mark.skipif((sys.platform, platform.machine()) not in _external._BARQ_LIBS,
                    reason="BARQ publishes no prebuilt library for this platform")
def test_barq_keeps_the_letters_and_refuses_the_constraint_options():
    _download("barq.tash")
    assert _bare(Diacritizer("barq").diacritize("ذهب إلى المدرسه")) == "ذهب إلى المدرسه"
    with pytest.raises(ValueError, match="ignores preserve_orthography"):
        Diacritizer("barq", preserve_orthography=True).diacritize("ذهب")
