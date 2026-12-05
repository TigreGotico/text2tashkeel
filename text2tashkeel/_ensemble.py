"""Agreement-gated ensemble: gate models decide where a mark goes, a value model which."""

from __future__ import annotations

import unicodedata

import numpy as np

from text2tashkeel import _registry
from text2tashkeel._rawi import _ORTHO_MARKS, _RawiBackend, _render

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
    """Agreement-gated ensemble (see
    docs/09-combining-models.md).

    The models split the job by their strengths:
      * one or more **gate** models decide WHERE a mark goes — they are
        well-calibrated on the mark / no-mark decision;
      * the **value** model (rawi) decides WHICH mark — it has the best per-marked
        position accuracy, but over-marks on its own.

    We keep the value model's predicted mark only at positions the gate approves,
    which suppresses the value model's confident over-marking. With several gates,
    ``combine='any'`` approves a position if ANY gate marks it (permissive — best
    on our benchmark), ``'all'`` requires every gate to mark it (strict). The
    result beats every single model. Costs one ONNX run per model per sentence.

    Alignment: rawi normalizes NFD (أ→ا), the gates NFC, but both yield one
    position per base letter, so we index-align with a length-check fallback (a
    gate whose length disagrees on a given sentence is skipped for it).
    """

    def __init__(self, gates, value: str = "rawi", combine: str = "any",
                 providers=None) -> None:
        self.gates = [_registry.build_backend(g, providers) for g in gates]
        self.value = _registry.build_backend(value, providers)
        self.combine = combine

    def diacritize(self, text: str) -> str:
        # Value model supplies WHICH mark via its class-per-char prediction. Both
        # rawi backends expose `_predict`; V1/V2 return (bare, cls) and V3 returns
        # (bare, gate, cls) — taking [0]/[-1] uses V3's *value* head and ignores its
        # own presence gate (the ensemble's gates decide WHERE).
        pred = self.value._predict(text)
        bare, cls = pred[0], pred[-1]
        if not bare:
            return text
        n = len(bare)
        # Fast path: gates expose mark_mask (argmax → bool, no string build/parse).
        # Identical result to _marks_of(gate.diacritize(text)), ~5× cheaper.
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
        if gate is not None and hasattr(self.value, "preserve_orthography"):
            # The value model's constraints already fixed the positions the
            # writing decided. A gate that says "no mark" there would delete a
            # human's tashkeel or a madda, so those positions pass every gate.
            from text2tashkeel.orthography import source_marks
            src_bare, src_marks = source_marks(text, _RawiBackend._normalize)
            if src_bare == bare:
                for i, marks in enumerate(src_marks):
                    if ((self.value.respect_existing and marks - _ORTHO_MARKS)
                            or (self.value.preserve_orthography and marks & _ORTHO_MARKS)):
                        gate[i] = True
        return _render(text, bare, cls, self.value.i2a, gate)
