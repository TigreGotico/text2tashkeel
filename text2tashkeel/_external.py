"""Third-party models that the wheel does not ship. Each file comes from its
upstream repository at a pinned commit and is checked against a sha256.

Both sources are GPL-3.0. text2tashkeel loads them at the caller's request and
redistributes neither.
"""

from __future__ import annotations

import ctypes
import hashlib
import http.client
import os
import platform
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import NamedTuple

from text2tashkeel import _hub

_RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"

_FASIH = ("riadassoum/Fasih", "2018299b0e5128d6b1ac63933758acfa6ebf76f8")
_BARQ = ("PlanetBlindTech/barq", "7f13736b9f330e7c89ab58790378626e35d72d19")

RAWI_FASIH = "rawi_fasih.onnx"
_BARQ_MODEL = "barq.tash"

# (sys.platform, machine) -> (local name, directory in the repo, sha256) of the
# prebuilt library that upstream publishes
_BARQ_LIBS = {
    ("linux", "x86_64"): ("libbarq.so", "linux",
                          "fbc08798a14ca1e05830265b2fcb492800620c324c13f12ad2caefef87bd8993"),
    ("win32", "AMD64"): ("barq.dll", "windows",
                         "a1c103de78a46237d412e39df70c936261477af46a420d8b93af3031b8b5bfe5"),
}

# local name -> ((repo, commit), path in the repo, sha256)
_FILES = {
    RAWI_FASIH: (_FASIH, f"third_party/rawi/{RAWI_FASIH}",
                 "8355b795ac252d1c26047036d256c228f1973eed7f5d1a50b9518eb94f6dbb61"),
    _BARQ_MODEL: (_BARQ, f"models/{_BARQ_MODEL}",
                  "ae609552ef3dc6791d32bce9c1c2a54d6aca7c2a020456f97d30b7cd8af414c3"),
    **{name: (_BARQ, f"{folder}/{name}", sha256) for name, folder, sha256 in _BARQ_LIBS.values()},
}


class ExternalFile(NamedTuple):
    """A file of the cache, by its local name."""

    name: str

    def path(self) -> str:
        return fetch(self.name)

    def cached(self) -> bool:
        return is_cached(self.name)


def cache_dir() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "text2tashkeel"


def _target(name: str) -> Path:
    (_, commit), _, _ = _FILES[name]
    return cache_dir() / commit[:12] / name


def is_cached(name: str) -> bool:
    """True when the cache has *name* with the pinned sha256."""
    target = _target(name)
    return target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == _FILES[name][2]


def fetch(name: str) -> str:
    """Path of *name* in the cache. Downloads it when the cache has no copy with the pinned sha256."""
    (repo, commit), path, sha256 = _FILES[name]
    target = _target(name)
    if is_cached(name):
        return str(target)
    url = _RAW.format(repo=repo, commit=commit, path=path)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except (OSError, http.client.HTTPException) as e:
        raise _hub._DownloadFailed(f"{url} (or put the file at {target})", e) from e
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise _hub._DownloadFailed(url, ValueError(f"sha256 is {got}, expected {sha256}"))
    target.parent.mkdir(parents=True, exist_ok=True)
    # A name of its own for each caller: two first uses at the same time must not share a partial file.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as partial:
        partial.write(data)
    os.replace(partial.name, target)
    return str(target)


class BarqBackend(_hub._Backend):
    """BARQ, a statistical and neural diacritizer in one native library
    (github.com/PlanetBlindTech/barq, GPL-3.0).

    ``TEXT2TASHKEEL_BARQ_LIB`` and ``TEXT2TASHKEEL_BARQ_MODEL`` point at a local
    build and model. Without them, the prebuilt library for this platform and
    the model come from the pinned upstream commit.

    BARQ's spelling restoration (ه to ة) is off: text2tashkeel adds marks and
    leaves the letters as written.
    """

    @staticmethod
    def files() -> list[ExternalFile | None]:
        """The cache files this backend fetches; a path set by environment variable needs no fetch.
        ``None`` stands for the library of a platform that upstream does not build for."""
        files = []
        if not os.environ.get("TEXT2TASHKEEL_BARQ_LIB"):
            lib = _BARQ_LIBS.get((sys.platform, platform.machine()))
            files.append(ExternalFile(lib[0]) if lib else None)
        if not os.environ.get("TEXT2TASHKEEL_BARQ_MODEL"):
            files.append(ExternalFile(_BARQ_MODEL))
        return files

    def __init__(self) -> None:
        lib_path = os.environ.get("TEXT2TASHKEEL_BARQ_LIB")
        if not lib_path:
            key = (sys.platform, platform.machine())
            if key not in _BARQ_LIBS:
                raise OSError(
                    f"BARQ publishes no prebuilt library for {key}. Build it from "
                    f"https://github.com/{_BARQ[0]} and set TEXT2TASHKEEL_BARQ_LIB."
                )
            lib_path = fetch(_BARQ_LIBS[key][0])
        model_path = os.environ.get("TEXT2TASHKEEL_BARQ_MODEL") or fetch(_BARQ_MODEL)
        try:
            lib = ctypes.CDLL(lib_path)
        except OSError as e:
            raise OSError(
                f"{lib_path} did not load ({e}). The prebuilt Linux library needs glibc 2.33 "
                f"or later. Build BARQ from https://github.com/{_BARQ[0]} and set "
                f"TEXT2TASHKEEL_BARQ_LIB."
            ) from e
        lib.barq_create.argtypes = [ctypes.c_char_p]
        lib.barq_create.restype = ctypes.c_void_p
        lib.barq_diacritize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                                        ctypes.POINTER(ctypes.c_size_t)]
        lib.barq_diacritize.restype = ctypes.c_void_p
        lib.barq_free_str.argtypes = [ctypes.c_void_p]
        lib.barq_free_str.restype = None
        lib.barq_set_restore_spelling.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.barq_set_restore_spelling.restype = None
        self._lib = lib
        self._handle = lib.barq_create(os.fsencode(model_path))
        if not self._handle:
            raise OSError(f"BARQ did not load the model {model_path}")
        lib.barq_set_restore_spelling(self._handle, 0)

    def diacritize(self, text: str) -> str:
        raw = text.encode("utf-8")
        n = ctypes.c_size_t(0)
        ptr = self._lib.barq_diacritize(self._handle, raw, len(raw), ctypes.byref(n))
        if not ptr:
            raise RuntimeError("BARQ returned no text")
        try:
            return ctypes.string_at(ptr, n.value).decode("utf-8")
        finally:
            self._lib.barq_free_str(ptr)
