"""text2tashkeel: adds the missing vowel marks (tashkeel) to Arabic text.

Pure onnxruntime and numpy. `available_models()` lists the models; every model
adds marks to the same base letters.

    >>> from text2tashkeel import Diacritizer
    >>> Diacritizer().diacritize("بسم الله الرحمن الرحيم")
    'بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ'

docs/ has the models, their scores and the credits.
"""

from __future__ import annotations

import functools as _functools

from . import _registry
from ._registry import (
    DEFAULT_MODEL, BUNDLED, EXTERNAL, UNCONSTRAINED, available_models, is_cached, register_model,
)
from .errors import ModelDownloadError, ModelLoadError, Text2TashkeelError
from .orthography import ORTHOGRAPHIC_MARKS, allowed_classes, pinned_class, project_class, source_marks
from .waqf import pausal
from .version import __version__

__all__ = [
    "Diacritizer", "diacritize", "available_models", "register_model", "is_cached",
    "Text2TashkeelError", "ModelDownloadError", "ModelLoadError",
    "pausal", "ORTHOGRAPHIC_MARKS", "source_marks", "allowed_classes", "pinned_class", "project_class",
    "DEFAULT_MODEL", "BUNDLED", "EXTERNAL", "UNCONSTRAINED", "__version__",
]


class Diacritizer:
    """A reusable diacritizer for one model.

    Args:
        model: a name from `available_models()`; default ``DEFAULT_MODEL``.
        providers: onnxruntime execution providers; default CPU.
        threads: onnxruntime intra- and inter-op threads, a positive int. With one
            intra-op thread the output is the same on every run. Default ``None``:
            ``TT_ORT_THREADS`` when set, else the onnxruntime default.
        waqf: drop the case and mood endings, which gives the spoken pausal form
            (see :mod:`text2tashkeel.waqf`). Default off.
        preserve_orthography: the model may not change a letter that the input
            spells, for example ⟨آ⟩ to ⟨أ⟩. Default on.
        respect_existing: the model keeps each mark that the input has. Default on.
        allow_restoration: the model may add a hamza to a letter that has none
            (⟨ا⟩ to ⟨أ⟩). Default off, so the output keeps every input letter.

    The three constraints apply to ``rawi-v2``, ``rawi-v2-int8``, ``rawi-ensemble``
    and ``rawi-fasih``. ``None`` gives the default. A constraint set on a model in
    ``UNCONSTRAINED`` raises :class:`ValueError`; these models can change a letter.

    The session loads on first use; a constraint set explicitly loads it at once.
    Give one sentence per call: docs/04-inference-pipeline.md tells why.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        providers=None,
        threads: int | None = None,
        waqf: bool = False,
        preserve_orthography: bool | None = None,
        respect_existing: bool | None = None,
        allow_restoration: bool | None = None,
    ) -> None:
        if model not in available_models():
            raise ValueError(f"unknown model {model!r}; choose from {available_models()}")
        if threads is not None and (not isinstance(threads, int) or threads < 1):
            raise ValueError(f"threads must be a positive int, not {threads!r}")
        self.model = model
        self.waqf = waqf
        self.preserve_orthography = preserve_orthography
        self.respect_existing = respect_existing
        self.allow_restoration = allow_restoration
        self._providers = providers
        self._threads = threads
        self._backend = None
        if (preserve_orthography, respect_existing, allow_restoration) != (None, None, None):
            # Built now, so a model that ignores a constraint raises here.
            self._backend = _registry.build_backend(
                model, providers, threads,
                preserve_orthography=preserve_orthography,
                respect_existing=respect_existing,
                allow_restoration=allow_restoration,
            )

    def _load(self):
        """The backend, built on first use."""
        if self._backend is None:
            self._backend = _registry.build_backend(
                self.model, self._providers, self._threads,
                preserve_orthography=self.preserve_orthography,
                respect_existing=self.respect_existing,
                allow_restoration=self.allow_restoration,
            )
        return self._backend

    def logits(self, text: str):
        """``(bare, logits, classes)``: the NFD text without its marks, a
        ``[len(bare), n_classes]`` float32 array before the constraints, and the mark
        string of each class; ``classes[0]`` is no mark. ``logits`` is ``None`` when
        *bare* is empty. For a gated model (``rawi-ensemble``, ``rawi-v3-int8``),
        class 0 is above the row maximum where the gate puts no mark.
        docs/05-api-reference.md gives the contract. ``rawi-v2``, ``rawi-v2-int8``,
        ``rawi-v3-int8`` and ``rawi-ensemble`` support it."""
        try:
            bare, logits = self._load()._logits(text)
        except NotImplementedError as e:
            raise NotImplementedError(f"model {self.model!r} {e}") from None
        return bare, logits, list(self._load().classes)

    def decode(self, bare: str, classes_per_char) -> str:
        """Recompose *bare* with one class id per character, as the model does."""
        try:
            return self._load().decode(bare, classes_per_char)
        except NotImplementedError as e:
            raise NotImplementedError(f"model {self.model!r} {e}") from None

    def diacritize(self, text: str) -> str:
        """*text* with the predicted marks."""
        out = self._load().diacritize(text)
        return pausal(out) if self.waqf else out

    __call__ = diacritize


@_functools.cache
def _default(model: str) -> Diacritizer:
    return Diacritizer(model)


def diacritize(text: str, model: str = DEFAULT_MODEL, waqf: bool = False) -> str:
    """*text* with the marks of a shared *model*; *waqf* as in :class:`Diacritizer`."""
    out = _default(model).diacritize(text)
    return pausal(out) if waqf else out
