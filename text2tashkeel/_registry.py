"""The model names, their backends, and the constraint flags."""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

from text2tashkeel import _external, _hub
from text2tashkeel._baselines import (
    _BilstmBackend, _CattBackend, _CattEDBackend, _LibtashkeelBackend, _ShakkalaBackend,
)
from text2tashkeel._ensemble import _EnsembleBackend
from text2tashkeel._rawi import _RawiBackend, _RawiV3Backend, _StitchedEnsembleBackend

_REGISTRY = {
    "bilstm": lambda p: _BilstmBackend(_hub._model_path("bilstm.onnx"), p),
    "bilstm-int8": lambda p: _BilstmBackend(_hub._model_path("bilstm.int8.onnx"), p),
    "rawi": lambda p: _RawiBackend(
        _hub._model_path("rawi.onnx"), _hub._model_path("rawi.vocab.json"), p
    ),
    # INT8-quantized rawi — essentially lossless (rawi has no attention), ~2.5 MB
    "rawi-int8": lambda p: _RawiBackend(
        _hub._model_path("rawi.int8.onnx"), _hub._model_path("rawi.vocab.json"), p
    ),
    # rawi V2 — same architecture, retrained with the V1 over-marking bug fixed
    # (pad with -100, default ignore_index); usable standalone, unlike V1.
    "rawi-v2": lambda p: _RawiBackend(
        _hub._model_path("rawi_v2.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    "rawi-v2-int8": lambda p: _RawiBackend(
        _hub._model_path("rawi_v2.int8.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    # rawi V3 — two-head gated model (presence + value heads in one network),
    # shares V2's vocab. Internalizes the rawi-v2+rawi gating into a single pass.
    "rawi-v3": lambda p: _RawiV3Backend(
        _hub._model_path("rawi_v3.onnx"), _hub._model_path("rawi_v2.vocab.json"), 0.5, p
    ),
    "rawi-v3-int8": lambda p: _RawiV3Backend(
        _hub._model_path("rawi_v3.int8.onnx"), _hub._model_path("rawi_v2.vocab.json"), 0.5, p
    ),
    "libtashkeel": lambda p: _LibtashkeelBackend(
        _hub._model_path("libtashkeel.onnx"), _hub._model_path("libtashkeel.maps.json"), p
    ),
    # ── third-party baselines (fetched from HF, not bundled) ────────────────
    "shakkala": lambda p: _ShakkalaBackend(
        _hub._model_path("shakkala.onnx"), _hub._model_path("shakkala.in_vocab.json"),
        _hub._model_path("shakkala.out_vocab.json"), p
    ),
    "shakkala-int8": lambda p: _ShakkalaBackend(
        _hub._model_path("shakkala.int8.onnx"), _hub._model_path("shakkala.in_vocab.json"),
        _hub._model_path("shakkala.out_vocab.json"), p
    ),
    "catt": lambda p: _CattBackend(_hub._model_path("catt.onnx"), p),
    "catt-int8": lambda p: _CattBackend(_hub._model_path("catt.int8.onnx"), p),
    # CATT encoder-decoder — autoregressive, out of tier, two ONNX (slow)
    "catt-ed": lambda p: _CattEDBackend(
        _hub._model_path("catt_ed_encoder.onnx"), _hub._model_path("catt_ed_decoder.onnx"), p),
    "catt-ed-int8": lambda p: _CattEDBackend(
        _hub._model_path("catt_ed_encoder.int8.onnx"), _hub._model_path("catt_ed_decoder.int8.onnx"), p),
    # ── agreement-gated ensembles ──────────────────────────────────────────
    # Naming: `gate(+gate…)+value` — the LAST model is the value (decides WHICH
    # mark); the preceding model(s) are gates (decide WHERE, OR-combined).
    # int8 value (rawi-int8) is lossless, so int8 variants match fp32 accuracy at
    # a smaller footprint.
    "bilstm+rawi": lambda p: _EnsembleBackend(["bilstm"], "rawi", "any", p),
    "bilstm+rawi-int8": lambda p: _EnsembleBackend(["bilstm"], "rawi-int8", "any", p),
    "libtashkeel+rawi": lambda p: _EnsembleBackend(["libtashkeel"], "rawi", "any", p),
    "libtashkeel+rawi-int8": lambda p: _EnsembleBackend(["libtashkeel"], "rawi-int8", "any", p),
    "bilstm-int8+rawi-int8": lambda p: _EnsembleBackend(["bilstm-int8"], "rawi-int8", "any", p),
    # best on the benchmark: gate = bilstm OR libtashkeel, value = rawi
    "bilstm+libtashkeel+rawi": lambda p: _EnsembleBackend(["bilstm", "libtashkeel"], "rawi", "any", p),
    "bilstm+libtashkeel+rawi-int8": lambda p: _EnsembleBackend(["bilstm", "libtashkeel"], "rawi-int8", "any", p),
    # in-family gate: rawi-v2 decides WHERE (best calibrated), rawi-v1 decides WHICH
    # (best per-marked accuracy). Beats rawi-v2 alone.
    "rawi-v2+rawi": lambda p: _EnsembleBackend(["rawi-v2"], "rawi", "any", p),
    "rawi-v2+rawi-int8": lambda p: _EnsembleBackend(["rawi-v2"], "rawi-int8", "any", p),
    # fully-int8 combo — both models quantized (gate rawi-v2-int8, value rawi-int8);
    # smallest top-tier option (~5 MB), int8 is lossless for these attention-free LSTMs
    "rawi-v2-int8+rawi-int8": lambda p: _EnsembleBackend(["rawi-v2-int8"], "rawi-int8", "any", p),
    # flagship: rawi-v2 gates WHERE, rawi-v3's value head supplies WHICH (best DER*).
    # Same vocab → ships as a single stitched ONNX (TigreGotico/rawi-ensemble,
    # tools/build_ensemble_v2v3_onnx.py). Here it composes the two bundled models.
    "rawi-v2+rawi-v3": lambda p: _EnsembleBackend(["rawi-v2"], "rawi-v3", "any", p),
    "rawi-v2-int8+rawi-v3-int8": lambda p: _EnsembleBackend(["rawi-v2-int8"], "rawi-v3-int8", "any", p),
    # flagship as a single stitched ONNX (one session.run) — the default. The
    # same two models as rawi-v2-int8+rawi-v3-int8, in one 4.9 MB file: DER
    # 2.03% here, 2.04%† composed († measured before the constraint flags
    # existed). The outputs differ only under the default constraints: the
    # composed gate decodes under them, and the stitched gate does not.
    "rawi-ensemble": lambda p: _StitchedEnsembleBackend(
        _hub._model_path("rawi_ensemble.int8.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    # Third-party, GPL-3.0, downloaded on first use (text2tashkeel/_external.py).
    # rawi-fasih is rawi-v3 fine-tuned for the Fasih voices; it keeps the rawi vocab
    # and the `gated_cls` output of the stitched ensemble.
    "rawi-fasih": lambda p: _StitchedEnsembleBackend(
        _external.fetch("rawi_fasih.onnx"), _hub._model_path("rawi_v2.vocab.json"), p
    ),
    "barq": lambda p: _external.BarqBackend(),
}

DEFAULT_MODEL = "rawi-ensemble"

# Models whose every weight ships inside the wheel — they work fully offline.
# The rest fetch their fp32 weights from Hugging Face on first use (see
# `_HF_SOURCES`) or need a bring-your-own file (see `register_model`).
BUNDLED = frozenset({
    "bilstm-int8", "rawi-int8", "rawi-v2-int8", "rawi-v3-int8", "rawi-ensemble",
    "bilstm-int8+rawi-int8", "rawi-v2-int8+rawi-int8", "rawi-v2-int8+rawi-v3-int8",
})

# Third-party models that download from their upstream repository on first use.
EXTERNAL = frozenset({"rawi-fasih", "barq"})

# Models with no constraint decoder: their decider (the model itself, or an
# ensemble's value model) is not a _RawiBackend or _StitchedEnsembleBackend. They
# can change a letter, and a constraint flag on them raises ValueError.
UNCONSTRAINED = frozenset({
    "bilstm", "bilstm-int8", "rawi-v3", "rawi-v3-int8", "libtashkeel",
    "shakkala", "shakkala-int8", "catt", "catt-int8", "catt-ed", "catt-ed-int8",
    "rawi-v2+rawi-v3", "rawi-v2-int8+rawi-v3-int8", "barq",
})

# Architecture name → backend factory for register_model(). A model trained on a
# different corpus typically reuses the rawi single-head ("rawi") or two-head
# ("rawi-v3") decode with its own ONNX + vocab.
_ARCHS = {
    "rawi": lambda onnx, vocab, thr, p: _RawiBackend(onnx, vocab, p),
    "rawi-v3": lambda onnx, vocab, thr, p: _RawiV3Backend(onnx, vocab, thr, p),
    "two-head": lambda onnx, vocab, thr, p: _RawiV3Backend(onnx, vocab, thr, p),
    "bilstm": lambda onnx, vocab, thr, p: _BilstmBackend(onnx, p),
    "libtashkeel": lambda onnx, vocab, thr, p: _LibtashkeelBackend(onnx, vocab, p),
    "stitched": lambda onnx, vocab, thr, p: _StitchedEnsembleBackend(onnx, vocab, p),
    "catt": lambda onnx, vocab, thr, p: _CattBackend(onnx, p),
    # catt-ed: onnx = encoder path, vocab = decoder path
    "catt-ed": lambda onnx, vocab, thr, p: _CattEDBackend(onnx, vocab, p),
    # for shakkala, `vocab` is a directory holding input_vocab_to_int.json +
    # output_int_to_vocab.json
    "shakkala": lambda onnx, vocab, thr, p: _ShakkalaBackend(
        onnx, str(Path(vocab) / "input_vocab_to_int.json"),
        str(Path(vocab) / "output_int_to_vocab.json"), p
    ),
}


def available_models(bundled_only: bool = False) -> list[str]:
    """Names accepted by `Diacritizer(model=...)`. With ``bundled_only=True``,
    only the models whose weights ship in the wheel (work offline)."""
    names = list(_REGISTRY)
    return [n for n in names if n in BUNDLED] if bundled_only else names


def register_model(name: str, onnx_path, vocab_path=None, *, arch: str = "rawi",
                   threshold: float = 0.5) -> None:
    """Register a model from your own files — e.g. one trained on a different
    corpus — so `Diacritizer(name)` can use it.

    Args:
        name: the model name to register (overrides an existing name if reused).
        onnx_path: path to your exported ONNX.
        vocab_path: path to the matching vocab JSON (``char_to_idx`` / ``diac_to_idx``
            for ``rawi``/``rawi-v3``/``stitched``; maps JSON for ``libtashkeel``).
            Not needed for ``bilstm`` (its vocab is inlined).
        arch: which decode to use — ``"rawi"`` (single head), ``"rawi-v3"`` /
            ``"two-head"``, ``"stitched"``, ``"bilstm"``, ``"libtashkeel"``,
            ``"catt"`` (Buckwalter transformer; ``vocab_path`` ignored),
            ``"catt-ed"`` (``onnx_path`` = the encoder, ``vocab_path`` = the decoder), or
            ``"shakkala"`` (``vocab_path`` = a directory holding
            ``input_vocab_to_int.json`` + ``output_int_to_vocab.json``).
        threshold: presence threshold for two-head models.

    Example::

        from text2tashkeel import register_model, Diacritizer
        register_model("my-rawi", "my_model.onnx", "my_vocab.json", arch="rawi")
        Diacritizer("my-rawi").diacritize("نص عربي")
    """
    if arch not in _ARCHS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(_ARCHS)}")
    onnx_path = str(onnx_path)
    vocab_path = str(vocab_path) if vocab_path is not None else None
    factory = _ARCHS[arch]
    _REGISTRY[name] = lambda p: factory(onnx_path, vocab_path, threshold, p)
    _build.cache_clear()


@lru_cache(maxsize=None)
def _build(model: str, providers_key):
    if model not in _REGISTRY:
        raise ValueError(
            f"unknown model {model!r}; choose from {available_models()}"
        )
    return _REGISTRY[model](list(providers_key) if providers_key else None)


#: The default constraints: a model may not rewrite a letter the writing spells,
#: may not overwrite a mark a human wrote, and may not restore a hamza.
_DEFAULT_CONSTRAINTS = (True, True, False)


def _apply_constraints(backend, preserve_orthography, respect_existing,
                       allow_restoration):
    """Set the constraints on *backend* and on any backend it delegates to.

    An ensemble's **value** model is the one that chooses the class, so setting
    them there is what makes the ensemble honour them too — the constraint rides
    with the decision, not with the wrapper.
    """
    if isinstance(backend, _EnsembleBackend):
        # Its gates and value model come from the shared cache. Copies carry the
        # constraints; the ONNX sessions stay shared.
        backend.value = copy.copy(backend.value)
        backend.gates = [copy.copy(g) for g in backend.gates]
    for b in (backend, getattr(backend, "value", None), *getattr(backend, "gates", ())):
        if b is None or not hasattr(b, "preserve_orthography"):
            continue
        b.preserve_orthography = preserve_orthography
        b.respect_existing = respect_existing
        b.allow_restoration = allow_restoration
    return backend


def build_backend(model: str, providers=None, *,
                  preserve_orthography: bool | None = None,
                  respect_existing: bool | None = None,
                  allow_restoration: bool | None = None):
    """Build (or fetch from cache) the backend for *model*.

    A constraint left at ``None`` takes its default on the models that support
    it: ``preserve_orthography`` and ``respect_existing`` on,
    ``allow_restoration`` off. Setting one on a model whose decoder cannot honour
    it raises :class:`ValueError`, because a silently ignored flag gives the
    caller a result they did not ask for.

    Backends are cached and shared, so a caller asking for non-default
    constraints gets a **fresh, unshared** instance — mutating a shared one would
    silently change every other caller's decoder.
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
    # An ensemble's value model chooses the class, so it is the one that must
    # honour the constraints.
    decider = shared.value if isinstance(shared, _EnsembleBackend) else shared
    if not hasattr(decider, "preserve_orthography"):
        raise ValueError(
            f"model {model!r} ignores {', '.join(flags)}; these constraints need "
            f"a model that decodes with them: rawi, rawi-v2, rawi-ensemble, their "
            f"INT8 variants, or an ensemble whose value model is one of them"
        )
    constraints = tuple(d if v is None else v for v, d in zip(requested.values(), _DEFAULT_CONSTRAINTS))
    if constraints == _DEFAULT_CONSTRAINTS:
        return shared
    fresh = _REGISTRY[model](list(providers) if providers else None)
    return _apply_constraints(fresh, *constraints)
