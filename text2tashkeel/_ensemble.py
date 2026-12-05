"""Agreement-gated ensemble: gate models decide where a mark goes, a value model which."""

from __future__ import annotations

import unicodedata

import numpy as np

from text2tashkeel import _registry
from text2tashkeel._rawi import _ORTHO_MARKS, _RawiBackend, _render
from text2tashkeel.orthography import source_marks

_MARK_SET = {chr(c) for c in range(0x64B, 0x653)}


def _marks_of(text: str) -> np.ndarray:
    """Per base character of `text`: True if it carries any tashkeel mark.
    Walks the NFC string, attaching trailing marks to the preceding base char."""
    flags: list[bool] = []
    has = False
    for ch in unicodedata.normalize("NFC", text):
        if ch in _MARK_SET:
            has = True
        else:
            if flags:
                flags[-1] = has
            flags.append(False)
            has = False
    if flags:
        flags[-1] = has
    return np.array(flags, dtype=bool)


class _EnsembleBackend:
    """The value model's class stays only where the gates mark the letter (see
    docs/09-combining-models.md). ``combine='any'`` takes the union of the gates,
    ``'all'`` the intersection. A gate whose mask length differs from the value
    model's base sequence on a sentence is skipped for that sentence."""

    def __init__(self, gates, value: str = "rawi", combine: str = "any",
                 providers=None) -> None:
        self.gates = [_registry.build_backend(g, providers) for g in gates]
        self.value = _registry.build_backend(value, providers)
        self.combine = combine

    def diacritize(self, text: str) -> str:
        # V1/V2 `_predict` gives (bare, cls), V3 (bare, gate, cls): V3's own gate is not used.
        pred = self.value._predict(text)
        bare, cls = pred[0], pred[-1]
        if not bare:
            return text
        n = len(bare)
        masks = []
        for g in self.gates:
            mm = getattr(g, "mark_mask", None)
            m = mm(text) if mm is not None else _marks_of(g.diacritize(text))
            if len(m) == n:
                masks.append(m)
        gate = None
        if masks:
            gate = masks[0].copy()
            for m in masks[1:]:
                gate = gate | m if self.combine == "any" else gate & m
        if gate is not None and self.value.constrained:
            # A position the writing decided passes every gate, so that no gate
            # deletes a human's tashkeel or a madda.
            for i, marks in enumerate(source_marks(text, _RawiBackend._normalize)[1]):
                if ((self.value.respect_existing and marks - _ORTHO_MARKS)
                        or (self.value.preserve_orthography and marks & _ORTHO_MARKS)):
                    gate[i] = True
        return _render(text, bare, cls, self.value.i2a, gate)
