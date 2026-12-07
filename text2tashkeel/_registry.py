"""The model names, their backends, and the constraint flags."""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Callable, NamedTuple

from text2tashkeel import _external, _hub
from text2tashkeel._hub import HubFile
from text2tashkeel.errors import ModelDownloadError, ModelLoadError, Text2TashkeelError
from text2tashkeel._baselines import (
    _BilstmBackend, _CattBackend, _CattEDBackend, _LibtashkeelBackend, _ShakkalaBackend,
)
from text2tashkeel._rawi import _RawiBackend, _RawiV3Backend, _StitchedEnsembleBackend

_ARCHS = {
    "rawi": lambda f, thr, runtime: _RawiBackend(f[0], f[1], runtime),
    "two-head": lambda f, thr, runtime: _RawiV3Backend(f[0], f[1], thr, runtime),
    "stitched": lambda f, thr, runtime: _StitchedEnsembleBackend(f[0], f[1], runtime),
    "bilstm": lambda f, thr, runtime: _BilstmBackend(f[0], runtime),
    "libtashkeel": lambda f, thr, runtime: _LibtashkeelBackend(f[0], f[1], runtime),
    "catt": lambda f, thr, runtime: _CattBackend(f[0], runtime),
    "catt-ed": lambda f, thr, runtime: _CattEDBackend(f[0], f[1], runtime),
    "shakkala": lambda f, thr, runtime: _ShakkalaBackend(f[0], f[1], f[2], runtime),
}


class _Model(NamedTuple):
    """A built-in model: its ``_ARCHS`` key, its files in the order the arch takes
    them, and whether it decodes with the constraint flags."""

    arch: str
    files: tuple | Callable[[], list]
    constrained: bool


_RAWI_VOCAB = HubFile("rawi_v2.vocab.json")
_SHAKKALA = "TigreGotico/shakkala-diacritizer"
_CATT = "TigreGotico/catt-diacritizer"
# Upstream names of the two Shakkala vocab files; register_model reads them from a directory.
_SHAKKALA_VOCABS = ("input_vocab_to_int.json", "output_int_to_vocab.json")

_MODELS = {
    "rawi-ensemble": _Model("stitched", (HubFile("rawi_ensemble.int8.onnx"), _RAWI_VOCAB), True),
    "rawi-v2": _Model("rawi", (HubFile("rawi_v2.onnx", "TigreGotico/rawi-v2"), _RAWI_VOCAB), True),
    "rawi-v2-int8": _Model("rawi", (HubFile("rawi_v2.int8.onnx"), _RAWI_VOCAB), True),
    "rawi-v3-int8": _Model("two-head", (HubFile("rawi_v3.int8.onnx"), _RAWI_VOCAB), True),
    "bilstm": _Model("bilstm", (HubFile("bilstm.onnx", "TigreGotico/bilstm-diacritizer"),), False),
    "libtashkeel": _Model("libtashkeel", (
        HubFile("libtashkeel.onnx", "TigreGotico/libtashkeel-diacritizer"),
        HubFile("libtashkeel.maps.json"),
    ), False),
    "shakkala-int8": _Model("shakkala", (
        HubFile("shakkala.int8.onnx", _SHAKKALA, "shakkala_v3.int8.onnx"),
        HubFile("shakkala.in_vocab.json", _SHAKKALA, _SHAKKALA_VOCABS[0]),
        HubFile("shakkala.out_vocab.json", _SHAKKALA, _SHAKKALA_VOCABS[1]),
    ), False),
    "catt-int8": _Model("catt", (HubFile("catt.int8.onnx", _CATT, "catt_eo.int8.onnx"),), False),
    "catt-ed-int8": _Model("catt-ed", (
        HubFile("catt_ed_encoder.int8.onnx", _CATT), HubFile("catt_ed_decoder.int8.onnx", _CATT),
    ), False),
    # GPL-3.0, downloaded from upstream on first use. rawi-v3 fine-tuned for the Fasih voices.
    "rawi-fasih": _Model("stitched", (_external.ExternalFile(_external.RAWI_FASIH), _RAWI_VOCAB), True),
    # The platform and two environment paths select the files, and the backend fetches them.
    "barq": _Model("barq", _external.BarqBackend.files, False),
}


def _files(model: str) -> list:
    """The files of a built-in *model*; ``None`` for a file that this platform cannot get."""
    files = _MODELS[model].files
    return files() if callable(files) else list(files)


def _constructor(row: _Model):
    if row.arch == "barq":
        return lambda runtime: _external.BarqBackend()
    return lambda runtime: _ARCHS[row.arch]([f.path() for f in row.files], 0.5, runtime)


_REGISTRY = {name: _constructor(row) for name, row in _MODELS.items()}

# Paths of the models that register_model adds.
_LOCAL = {}

DEFAULT_MODEL = "rawi-ensemble"

# Every weight ships inside the wheel.
BUNDLED = frozenset(
    name for name, row in _MODELS.items()
    if not callable(row.files) and all(isinstance(f, HubFile) and f.repo is None for f in row.files)
)

EXTERNAL = frozenset(
    name for name, row in _MODELS.items()
    if callable(row.files) or any(isinstance(f, _external.ExternalFile) for f in row.files)
)

# A constraint flag on these models raises ValueError; they can change a letter.
UNCONSTRAINED = frozenset(name for name, row in _MODELS.items() if not row.constrained)


def available_models(bundled_only: bool = False) -> list[str]:
    """Names accepted by `Diacritizer(model=...)`; with *bundled_only*, those that work offline."""
    return [n for n in _REGISTRY if n in BUNDLED] if bundled_only else list(_REGISTRY)


def constrained_models() -> list[str]:
    """The built-in models that decode with the constraint flags."""
    return [n for n in _REGISTRY if n not in UNCONSTRAINED and n not in _LOCAL]


def register_model(name: str, onnx_path, vocab_path=None, *, arch: str = "rawi",
                   threshold: float = 0.5) -> None:
    """Make `Diacritizer(name)` load your own ONNX file. A reused name replaces the model.

    *arch* selects the decode: ``rawi`` and ``stitched`` (vocab JSON with ``char_to_idx``
    and ``diac_to_idx``), ``two-head`` (the same vocab; *threshold* is the presence
    threshold), ``libtashkeel`` (maps JSON), ``bilstm`` and ``catt`` (no vocab),
    ``catt-ed`` (*onnx_path* is the encoder, *vocab_path* the decoder), ``shakkala``
    (*vocab_path* is a directory with ``input_vocab_to_int.json`` and
    ``output_int_to_vocab.json``).

        register_model("my-rawi", "my_model.onnx", "my_vocab.json", arch="rawi")
        Diacritizer("my-rawi").diacritize("نص عربي")
    """
    if arch not in _ARCHS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(_ARCHS)}")
    onnx_path = str(onnx_path)
    vocab_path = str(vocab_path) if vocab_path is not None else None
    files = [onnx_path, vocab_path]
    if arch == "shakkala":
        files[1:] = [str(Path(vocab_path) / f) for f in _SHAKKALA_VOCABS]
    factory = _ARCHS[arch]
    _REGISTRY[name] = lambda runtime: factory(files, threshold, runtime)
    _LOCAL[name] = [x for x in (onnx_path, vocab_path) if x is not None]
    _build.cache_clear()


@lru_cache(maxsize=None)
def _build(model: str, providers_key, threads):
    if model not in _REGISTRY:
        raise ValueError(f"unknown model {model!r}; choose from {available_models()}")
    return _load(model, _hub.Runtime(list(providers_key) if providers_key else None, threads))


def _load(model: str, runtime):
    """A new backend. A file that does not download raises ModelDownloadError, one that does not load ModelLoadError."""
    try:
        return _REGISTRY[model](runtime)
    except _hub._DownloadFailed as e:
        raise ModelDownloadError(model, e.source, e.cause) from e.cause
    except Text2TashkeelError:
        raise
    except Exception as e:
        raise ModelLoadError(model, e) from e


def is_cached(model: str) -> bool:
    """True when every file of *model* is on disk, so it loads with no network. Makes no request."""
    if model not in _REGISTRY:
        raise ValueError(f"unknown model {model!r}; choose from {available_models()}")
    if model in BUNDLED:
        return True
    if model in _LOCAL:
        return all(Path(p).exists() for p in _LOCAL[model])
    return all(f is not None and f.cached() for f in _files(model))


# A model may not rewrite a letter the writing spells, may not overwrite a mark a
# human wrote, and may not restore a hamza.
_DEFAULT_CONSTRAINTS = (True, True, False)


def build_backend(model: str, providers=None, threads: int | None = None, *,
                  preserve_orthography: bool | None = None,
                  respect_existing: bool | None = None,
                  allow_restoration: bool | None = None):
    """The cached backend for *model*, or a copy of it for non-default constraints.

    A copy shares the onnxruntime session of the cached backend. The cache key holds
    *providers* and *threads*, so two thread counts never share a session.

    A constraint left at ``None`` takes its default. A constraint set on an
    unconstrained model raises :class:`ValueError`.
    """
    shared = _build(model, tuple(providers) if providers else None, threads)
    requested = {
        "preserve_orthography": preserve_orthography,
        "respect_existing": respect_existing,
        "allow_restoration": allow_restoration,
    }
    flags = [name for name, value in requested.items() if value is not None]
    if not flags:
        return shared
    if not shared.constrained:
        raise ValueError(
            f"model {model!r} ignores {', '.join(flags)}; these constraints need "
            f"a model that decodes with them: {', '.join(constrained_models())}"
        )
    constraints = tuple(d if v is None else v for v, d in zip(requested.values(), _DEFAULT_CONSTRAINTS))
    if constraints[2] and not constraints[0]:
        raise ValueError(
            "allow_restoration=True needs preserve_orthography: restoration relaxes the "
            "orthography constraint, and preserve_orthography=False removes that constraint"
        )
    if constraints == _DEFAULT_CONSTRAINTS:
        return shared
    fresh = copy.copy(shared)  # shares the session and the vocabulary
    fresh.preserve_orthography, fresh.respect_existing, fresh.allow_restoration = constraints
    return fresh
