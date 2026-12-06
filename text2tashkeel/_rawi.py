"""The rawi backends: single head (V1, V2), two heads (V3) and the stitched ensemble.

Source: huggingface.co/TigreGotico/rawi
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np

from text2tashkeel import _hub
from text2tashkeel.orthography import (
    ORTHOGRAPHIC_MARKS as _ORTHO_MARKS, allowed_classes, pinned_class, project_class, source_marks,
)


def _bare(text: str) -> str:
    """The NFD base characters of *text*: the model input."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


class _RawiVocab(_hub._Backend):
    """A session and the char and class vocabulary of a rawi vocab JSON."""

    def __init__(self, onnx_path: Path, vocab_path: Path, providers) -> None:
        v = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.c2i = dict(v["char_to_idx"])
        self.i2d = {i: s for s, i in dict(v["diac_to_idx"]).items()}
        self.i2a = _arabic_classes(self.i2d)
        self.unk = self.c2i.get("<UNK>", 1)
        self.sess = _hub._session(onnx_path, providers)

    def _ids(self, bare: str) -> np.ndarray:
        return np.array([[self.c2i.get(c, self.unk) for c in bare]], dtype=np.int64)

    @property
    def classes(self):
        """The diacritic class strings, indexed by class id."""
        return [self.i2d[i] for i in range(len(self.i2d))]


class _RawiBackend(_RawiVocab):
    """Port of rawi's notebook decode. The input is NFD with every Mn mark removed,
    so a hamza or a madda is a class, not part of the letter. Marks go on letters
    (Unicode L*) only."""

    constrained = True

    def __init__(self, onnx_path: Path, vocab_path: Path, providers=None,
                 preserve_orthography: bool = True,
                 respect_existing: bool = True,
                 allow_restoration: bool = False) -> None:
        super().__init__(onnx_path, vocab_path, providers)
        self.preserve_orthography = preserve_orthography
        self.respect_existing = respect_existing
        self.allow_restoration = allow_restoration
        self._masks = {}

    @staticmethod
    def _normalize(text: str) -> str:
        return unicodedata.normalize("NFD", text)

    def _logits(self, text: str):
        """(bare_chars, logits[T, C]) on the NFD base sequence, before any decision."""
        bare = _bare(text)
        if not bare:
            return bare, None
        return bare, self.sess.run(["output"], {"input": self._ids(bare)})[0][0]

    def _predict(self, text: str):
        """(bare_chars, class per char). The constraints mask the classes that
        contradict the source before the argmax (see text2tashkeel/orthography.py)."""
        bare, logits = self._logits(text)
        if logits is None:
            return bare, None
        if not (self.preserve_orthography or self.respect_existing):
            return bare, logits.argmax(-1)
        return bare, self._constrained_argmax(text, logits)

    def _constrained_argmax(self, text: str, logits):
        bare, src_marks = source_marks(text, self._normalize)
        classes = self.classes
        mask = np.ones(logits.shape, dtype=bool)
        fixed = {}
        for i, (ch, marks) in enumerate(zip(bare, src_marks)):
            if not unicodedata.category(ch).startswith("L"):
                fixed[i] = 0
                continue
            if self.respect_existing and (marks - _ORTHO_MARKS):
                pin = pinned_class(classes, marks)
                if pin >= 0:
                    fixed[i] = pin
                    continue
            if self.preserve_orthography:
                mask[i] = self._allowed(classes, marks)
        # argmax takes the first maximum, so a tie goes to the lowest allowed id.
        masked = np.where(mask, logits, -np.inf)
        out = masked.argmax(-1)
        # A row where each allowed logit is -inf still gets an allowed class.
        dead = np.isneginf(masked.max(-1))
        out[dead] = mask[dead].argmax(-1)
        for i, c in fixed.items():
            out[i] = c
        return out

    def _allowed(self, classes, marks) -> np.ndarray:
        key = (frozenset(marks), self.allow_restoration)
        if key not in self._masks:
            mask = np.zeros(len(classes), dtype=bool)
            mask[allowed_classes(classes, marks, self.allow_restoration)] = True
            self._masks[key] = mask
        return self._masks[key]

    def decode(self, bare: str, pred) -> str:
        """Recompose *bare* with one predicted class per character."""
        out = "".join(
            ch + (self.i2d[int(p)] if unicodedata.category(ch).startswith("L") else "")
            for ch, p in zip(bare, pred)
        )
        return unicodedata.normalize("NFC", out)

    def diacritize(self, text: str) -> str:
        bare, pred = self._predict(text)
        if not bare:
            return text
        return _render(text, bare, pred, self.i2a)


class _RawiV3Backend(_RawiBackend):
    """rawi V3: a presence head (does this letter carry a mark?) and a value head
    (which mark?) on one BiLSTM. The constraints mask the value head. The gate
    decides where a mark goes, except on a letter whose written mark the
    constraints keep: the gate is open there."""

    def __init__(self, onnx_path: Path, vocab_path: Path, threshold: float = 0.5,
                 providers=None, preserve_orthography: bool = True,
                 respect_existing: bool = True,
                 allow_restoration: bool = False) -> None:
        super().__init__(onnx_path, vocab_path, providers, preserve_orthography,
                         respect_existing, allow_restoration)
        self.threshold = threshold

    # The single-head logits and decode ignore the presence gate, so they would give a wrong result here.
    _logits = _hub._Backend._logits
    decode = _hub._Backend.decode

    def _predict(self, text: str):
        bare = _bare(text)
        if not bare:
            return bare, None, None
        pres, val = self.sess.run(["presence", "value"], {"input": self._ids(bare)})
        gate = (1.0 / (1.0 + np.exp(-pres[0]))) > self.threshold
        logits = val[0]
        if not (self.preserve_orthography or self.respect_existing):
            return bare, gate, logits.argmax(-1)
        _, src_marks = source_marks(text, self._normalize)
        classes = self.classes
        for i, marks in enumerate(src_marks):
            if ((self.preserve_orthography and marks & _ORTHO_MARKS)
                    or (self.respect_existing and marks - _ORTHO_MARKS
                        and pinned_class(classes, marks) >= 0)):
                gate[i] = True
        return bare, gate, self._constrained_argmax(text, logits)

    def diacritize(self, text: str) -> str:
        bare, gate, cls = self._predict(text)
        if not bare:
            return text
        return _render(text, bare, cls, self.i2a, gate)


def _kept_marks(text: str) -> list[str]:
    """Per base char of the NFD text: the non-Arabic marks on it (é keeps its
    acute)."""
    kept = []
    for c in unicodedata.normalize("NFD", text):
        if unicodedata.category(c) != "Mn":
            kept.append("")
        elif kept and not _is_arabic_mark(c):
            kept[-1] += c
    return kept


def _is_arabic_mark(c: str) -> bool:
    return "ؐ" <= c <= "ۿ"


def _arabic_classes(i2d: dict) -> dict:
    """The class table without its non-Arabic marks: the output takes those from
    the source, never from the model."""
    return {i: "".join(c for c in s if _is_arabic_mark(c)) for i, s in i2d.items()}


def _render(text: str, bare: str, cls, i2a: dict, gate=None) -> str:
    """Recompose *bare* with one class per letter and the source's own
    non-Arabic marks. A letter whose *gate* is False gets no class."""
    out = []
    for i, (ch, kept, c) in enumerate(zip(bare, _kept_marks(text), cls)):
        out.append(ch + kept)
        if unicodedata.category(ch).startswith("L") and (gate is None or gate[i]):
            out.append(i2a[int(c)])
    return unicodedata.normalize("NFC", "".join(out))


class _StitchedEnsembleBackend(_RawiVocab):
    """rawi-v2 gate and rawi-v3 value head in one ONNX graph (see
    tools/build_ensemble_v2v3_onnx.py); output `gated_cls` is one class id per
    position. The gate inside the graph decodes without the constraints."""

    constrained = True

    def __init__(self, onnx_path: Path, vocab_path: Path, providers=None,
                 preserve_orthography: bool = True,
                 respect_existing: bool = True,
                 allow_restoration: bool = False) -> None:
        super().__init__(onnx_path, vocab_path, providers)
        self.preserve_orthography = preserve_orthography
        self.respect_existing = respect_existing
        self.allow_restoration = allow_restoration

    def diacritize(self, text: str) -> str:
        bare = _bare(text)
        if not bare:
            return text
        cls = list(self.sess.run(["gated_cls"], {"input": self._ids(bare)})[0][0])

        # The graph gives a decision, not logits, so the constraints project the
        # decided class instead of masking.
        if self.preserve_orthography or self.respect_existing:
            _, src_marks = source_marks(text, _RawiBackend._normalize)
            classes = self.classes
            for i, ch in enumerate(bare):
                if not unicodedata.category(ch).startswith("L"):
                    continue
                marks = src_marks[i]
                if self.respect_existing and (marks - _ORTHO_MARKS):
                    pin = pinned_class(classes, marks)
                    if pin >= 0:
                        cls[i] = pin
                        continue
                if self.preserve_orthography:
                    cls[i] = project_class(
                        classes, int(cls[i]), marks, self.allow_restoration)

        return _render(text, bare, cls, self.i2a)
