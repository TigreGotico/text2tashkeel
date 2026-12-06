"""The model names, their backends, and the constraint flags."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from text2tashkeel import _external, _hub
from text2tashkeel.errors import ModelDownloadError, ModelLoadError, Text2TashkeelError
from text2tashkeel._baselines import (
    _BilstmBackend, _CattBackend, _CattEDBackend, _LibtashkeelBackend, _ShakkalaBackend,
)
from text2tashkeel._rawi import _RawiBackend, _RawiV3Backend, _StitchedEnsembleBackend

_REGISTRY = {
    "rawi-ensemble": lambda p: _StitchedEnsembleBackend(
        _hub._model_path("rawi_ensemble.int8.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    "rawi-v2": lambda p: _RawiBackend(
        _hub._model_path("rawi_v2.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    "rawi-v2-int8": lambda p: _RawiBackend(
        _hub._model_path("rawi_v2.int8.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    "rawi-v3-int8": lambda p: _RawiV3Backend(
        _hub._model_path("rawi_v3.int8.onnx"), _hub._model_path("rawi_v2.vocab.json"), 0.5, p
    ),
    "bilstm": lambda p: _BilstmBackend(_hub._model_path("bilstm.onnx"), p),
    "libtashkeel": lambda p: _LibtashkeelBackend(
        _hub._model_path("libtashkeel.onnx"), _hub._model_path("libtashkeel.maps.json"), p
    ),
    "shakkala-int8": lambda p: _ShakkalaBackend(
        _hub._model_path("shakkala.int8.onnx"), _hub._model_path("shakkala.in_vocab.json"),
        _hub._model_path("shakkala.out_vocab.json"), p
    ),
    "catt-int8": lambda p: _CattBackend(_hub._model_path("catt.int8.onnx"), p),
    "catt-ed-int8": lambda p: _CattEDBackend(
        _hub._model_path("catt_ed_encoder.int8.onnx"), _hub._model_path("catt_ed_decoder.int8.onnx"), p),
    # GPL-3.0, downloaded from upstream on first use. rawi-v3 fine-tuned for the Fasih voices.
    "rawi-fasih": lambda p: _StitchedEnsembleBackend(
        _external.fetch("rawi_fasih.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    "barq": lambda p: _external.BarqBackend(),
}

# The files of each model: (Hugging Face or bundled files, external cache names).
_FILES = {
    "rawi-ensemble": (("rawi_ensemble.int8.onnx", "rawi_v2.vocab.json"), ()),
    "rawi-v2": (("rawi_v2.onnx", "rawi_v2.vocab.json"), ()),
    "rawi-v2-int8": (("rawi_v2.int8.onnx", "rawi_v2.vocab.json"), ()),
    "rawi-v3-int8": (("rawi_v3.int8.onnx", "rawi_v2.vocab.json"), ()),
    "bilstm": (("bilstm.onnx",), ()),
    "libtashkeel": (("libtashkeel.onnx", "libtashkeel.maps.json"), ()),
    "shakkala-int8": (("shakkala.int8.onnx", "shakkala.in_vocab.json", "shakkala.out_vocab.json"), ()),
    "catt-int8": (("catt.int8.onnx",), ()),
    "catt-ed-int8": (("catt_ed_encoder.int8.onnx", "catt_ed_decoder.int8.onnx"), ()),
    "rawi-fasih": (("rawi_v2.vocab.json",), ("rawi_fasih.onnx",)),
}

# Paths of the models that register_model adds.
_LOCAL = {}

DEFAULT_MODEL = "rawi-ensemble"

# Every weight ships inside the wheel.
BUNDLED = frozenset({"rawi-ensemble", "rawi-v2-int8", "rawi-v3-int8"})

EXTERNAL = frozenset({"rawi-fasih", "barq"})

# A constraint flag on these models raises ValueError; they can change a letter.
UNCONSTRAINED = frozenset({
    "bilstm", "libtashkeel", "shakkala-int8", "catt-int8", "catt-ed-int8", "barq",
})

_ARCHS = {
    "rawi": lambda onnx, vocab, thr, p: _RawiBackend(onnx, vocab, p),
    "two-head": lambda onnx, vocab, thr, p: _RawiV3Backend(onnx, vocab, thr, p),
    "stitched": lambda onnx, vocab, thr, p: _StitchedEnsembleBackend(onnx, vocab, p),
    "bilstm": lambda onnx, vocab, thr, p: _BilstmBackend(onnx, p),
    "libtashkeel": lambda onnx, vocab, thr, p: _LibtashkeelBackend(onnx, vocab, p),
    "catt": lambda onnx, vocab, thr, p: _CattBackend(onnx, p),
    "catt-ed": lambda onnx, vocab, thr, p: _CattEDBackend(onnx, vocab, p),
    "shakkala": lambda onnx, vocab, thr, p: _ShakkalaBackend(
        onnx, str(Path(vocab) / "input_vocab_to_int.json"),
        str(Path(vocab) / "output_int_to_vocab.json"), p
    ),
}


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
    factory = _ARCHS[arch]
    _REGISTRY[name] = lambda p: factory(onnx_path, vocab_path, threshold, p)
    _LOCAL[name] = [x for x in (onnx_path, vocab_path) if x is not None]
    _build.cache_clear()


@lru_cache(maxsize=None)
def _build(model: str, providers_key):
    if model not in _REGISTRY:
        raise ValueError(f"unknown model {model!r}; choose from {available_models()}")
    return _load(model, list(providers_key) if providers_key else None)


def _load(model: str, providers):
    """A new backend. A file that does not download raises ModelDownloadError, one that does not load ModelLoadError."""
    try:
        return _REGISTRY[model](providers)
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
    if model == "barq":
        return all(name and _external.is_cached(name) for name in _external.BarqBackend.files())
    hub_files, external_files = _FILES[model]
    return (all(_hub._cached_path(f) for f in hub_files)
            and all(_external.is_cached(f) for f in external_files))


# A model may not rewrite a letter the writing spells, may not overwrite a mark a
# human wrote, and may not restore a hamza.
_DEFAULT_CONSTRAINTS = (True, True, False)


def build_backend(model: str, providers=None, *,
                  preserve_orthography: bool | None = None,
                  respect_existing: bool | None = None,
                  allow_restoration: bool | None = None):
    """The cached backend for *model*, or a fresh one for non-default constraints.

    A constraint left at ``None`` takes its default. A constraint set on an
    unconstrained model raises :class:`ValueError`.
    """
    shared = _build(model, tuple(providers) if providers else None)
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
    fresh = _load(model, list(providers) if providers else None)
    fresh.preserve_orthography, fresh.respect_existing, fresh.allow_restoration = constraints
    return fresh
