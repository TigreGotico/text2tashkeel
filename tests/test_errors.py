"""ModelDownloadError, ModelLoadError and is_cached, for a wheel install with no rawi-v2 file."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import text2tashkeel
from text2tashkeel import ModelDownloadError, ModelLoadError, Text2TashkeelError, _hub, _registry, is_cached

hf_constants = pytest.importorskip("huggingface_hub.constants")

SOURCE_MODELS = Path(_hub.__file__).parent / "models"
DEAD = "http://10.255.255.1"
SHA = "0" * 40

# Runs in a child process: env sets HF_ENDPOINT, HF_HOME and HF_HUB_OFFLINE before huggingface_hub imports.
CHILD = """
import json, socket, sys, time
from pathlib import Path
from text2tashkeel import Diacritizer, _hub
_hub._MODELS_DIR = Path(sys.argv[1])
requests = []
if sys.argv[2] == "guard":
    def connect(self, address):
        requests.append(str(address))
        raise OSError("network blocked by the test")
    socket.socket.connect = connect
start = time.monotonic()
try:
    out, error, cause = Diacritizer("rawi-v2").diacritize("كتب"), None, None
except Exception as e:
    out, error, cause = None, type(e).__name__, type(e.__cause__).__name__
print(json.dumps({"seconds": time.monotonic() - start, "out": out, "error": error,
                  "cause": cause, "requests": requests}))
"""


@pytest.fixture(autouse=True)
def fresh_backends():
    _registry._build.cache_clear()
    yield
    _registry._build.cache_clear()


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    """A models directory like the wheel's: the vocab, and no rawi_v2.onnx."""
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(SOURCE_MODELS / "rawi_v2.vocab.json", models)
    monkeypatch.setattr(_hub, "_MODELS_DIR", models)
    return models


def _hf_home(root: Path, onnx: bytes | None) -> Path:
    """An HF_HOME; with *onnx*, its hub cache holds TigreGotico/rawi-v2 rawi_v2.onnx."""
    home = root / "hf"
    repo = home / "hub" / "models--TigreGotico--rawi-v2"
    (repo / "refs").mkdir(parents=True)
    if onnx is not None:
        (repo / "refs" / "main").write_text(SHA)
        snapshot = repo / "snapshots" / SHA
        snapshot.mkdir(parents=True)
        (snapshot / "rawi_v2.onnx").write_bytes(onnx)
    return home


def _child(models: Path, home: Path, guard: bool, **env) -> dict:
    environ = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    environ.update(HF_HOME=str(home), **env)
    environ["PYTHONPATH"] = os.pathsep.join([str(Path(text2tashkeel.__file__).parents[1]),
                                             environ.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, "-c", CHILD, str(models), "guard" if guard else "open"],
                          env=environ, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def _block_network(monkeypatch):
    def connect(self, address):
        raise AssertionError(f"network request to {address}")

    monkeypatch.setattr(socket.socket, "connect", connect)


def test_a_dead_endpoint_and_an_empty_cache_raise_in_less_than_30_s(wheel, tmp_path):
    start = time.monotonic()
    got = _child(wheel, _hf_home(tmp_path, None), guard=False, HF_ENDPOINT=DEAD)
    wall = time.monotonic() - start
    assert got["error"] == "ModelDownloadError"
    assert got["cause"] in {"ConnectTimeout", "ConnectError"}
    assert got["seconds"] < 30
    assert wall < 30


@pytest.mark.parametrize("env", [{"HF_HUB_OFFLINE": "1"}, {"HF_ENDPOINT": DEAD}], ids=["offline", "dead-endpoint"])
def test_a_cached_model_loads_with_no_request(wheel, tmp_path, env):
    home = _hf_home(tmp_path, (SOURCE_MODELS / "rawi_v2.onnx").read_bytes())
    got = _child(wheel, home, guard=True, **env)
    assert got["error"] is None
    assert got["out"] == "كَتَبَ"
    assert got["requests"] == []


def test_is_cached_answers_with_no_request(wheel, tmp_path, monkeypatch):
    _block_network(monkeypatch)
    empty = _hf_home(tmp_path / "empty", None) / "hub"
    full = _hf_home(tmp_path / "full", b"onnx bytes") / "hub"
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(empty))
    assert is_cached("rawi-ensemble") is True
    assert is_cached("rawi-v2") is False
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(full))
    assert is_cached("rawi-v2") is True
    assert is_cached("bilstm") is False


def test_is_cached_reads_the_external_cache(tmp_path, monkeypatch):
    _block_network(monkeypatch)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert is_cached("rawi-fasih") is False
    monkeypatch.setenv("TEXT2TASHKEEL_BARQ_LIB", "/lib.so")
    monkeypatch.setenv("TEXT2TASHKEEL_BARQ_MODEL", "/model.tash")
    assert is_cached("barq") is True


def test_is_cached_refuses_an_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        is_cached("no-such-model")


def test_a_corrupt_cached_file_raises_model_load_error(wheel, tmp_path, monkeypatch):
    _block_network(monkeypatch)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(_hf_home(tmp_path, b"not an onnx graph") / "hub"))
    with pytest.raises(ModelLoadError, match="'rawi-v2'") as e:
        text2tashkeel.Diacritizer("rawi-v2").diacritize("كتب")
    assert e.value.model_id == "rawi-v2"
    assert e.value.__cause__ is not None
    assert "rawi_v2.onnx" in str(e.value.__cause__)


def test_a_corrupt_vocab_raises_model_load_error(wheel):
    (wheel / "rawi_v2.vocab.json").write_text("{")
    shutil.copy(SOURCE_MODELS / "rawi_v2.int8.onnx", wheel)
    with pytest.raises(ModelLoadError) as e:
        text2tashkeel.Diacritizer("rawi-v2-int8")._load()
    assert isinstance(e.value.__cause__, json.JSONDecodeError)


def test_no_hf_extra_raises_model_download_error_that_names_the_extra(wheel, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ModelDownloadError, match=r"text2tashkeel\[hf\]") as e:
        text2tashkeel.Diacritizer("rawi-v2").diacritize("كتب")
    assert isinstance(e.value.__cause__, ImportError)
    assert e.value.model_id == "rawi-v2"
    assert isinstance(e.value, Text2TashkeelError)


def test_the_names_are_exported():
    for name in ("Text2TashkeelError", "ModelDownloadError", "ModelLoadError", "is_cached"):
        assert name in text2tashkeel.__all__
    assert issubclass(ModelLoadError, Text2TashkeelError)
    assert not issubclass(ModelLoadError, ValueError)


@pytest.mark.parametrize("err", [
    ModelDownloadError("rawi-v2", "rawi_v2.onnx", OSError("down")),
    ModelLoadError("rawi-v2", ValueError("bad graph")),
])
def test_errors_survive_pickle_and_copy(err):
    import copy
    import pickle
    for clone in (pickle.loads(pickle.dumps(err)), copy.copy(err)):
        assert type(clone) is type(err)
        assert str(clone) == str(err)
        assert clone.model_id == err.model_id


def test_missing_bundled_file_raises_with_no_request(monkeypatch, tmp_path):
    def refuse(*a, **k):
        raise AssertionError("a missing bundled file must not reach the network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(_hub, "_MODELS_DIR", tmp_path)
    _registry._build.cache_clear()
    with pytest.raises(ModelDownloadError, match="reinstall"):
        text2tashkeel.Diacritizer("rawi-ensemble").diacritize("كتب")
    _registry._build.cache_clear()
