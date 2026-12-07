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
    ALIFS, ORTHOGRAPHIC_MARKS as _ORTHO_MARKS, allowed_classes, hamza_folds, pinned_class, project_class, source_marks,
)


def _nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def _bare(nfd: str) -> str:
    """The base characters of NFD text: the model input."""
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


class _RawiVocab(_hub._Backend):
    """A session and the char and class vocabulary of a rawi vocab JSON."""

    def __init__(self, onnx_path: Path, vocab_path: Path, providers) -> None:
        v = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.c2i = dict(v["char_to_idx"])
        self.i2d = {i: s for s, i in dict(v["diac_to_idx"]).items()}
        self.i2a = _arabic_classes(self.i2d)
        self.classes = tuple(self.i2d[i] for i in range(len(self.i2d)))
        self.unk = self.c2i.get("<UNK>", 1)
        self.sess = _hub._session(onnx_path, providers)

    def _ids(self, bare: str) -> np.ndarray:
        return np.array([[self.c2i.get(c, self.unk) for c in bare]], dtype=np.int64)

    def decode(self, bare: str, pred) -> str:
        """Recompose *bare* with one class per character, as ``diacritize`` writes it:
        the Arabic marks of the class, on letters only."""
        return _render(bare, bare, pred, self.i2a)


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
        self._folds = hamza_folds(self.classes)

    def _logits(self, text: str):
        """(bare_chars, logits[T, C]) on the NFD base sequence, before any decision."""
        bare = _bare(_nfd(text))
        if not bare:
            return bare, None
        return bare, self._run(bare)

    def _run(self, bare: str):
        return self.sess.run(["output"], {"input": self._ids(bare)})[0][0]

    def _predict(self, nfd: str):
        """(bare_chars, class per char) of NFD text. The constraints mask the classes
        that contradict the source before the argmax (see text2tashkeel/orthography.py)."""
        bare = _bare(nfd)
        if not bare:
            return bare, None
        logits = self._run(bare)
        if not (self.preserve_orthography or self.respect_existing):
            return bare, logits.argmax(-1)
        return bare, self._constrained_argmax(nfd, logits)

    def _constrained_argmax(self, nfd: str, logits):
        bare, src_marks = source_marks(nfd, str)
        classes = self.classes
        mask = np.ones(logits.shape, dtype=bool)
        fixed = {}
        bare_alifs = []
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
                mask[i] = self._allowed(classes, marks, ch)
                if ch == "ا" and not self.allow_restoration and not marks & _ORTHO_MARKS:
                    bare_alifs.append(i)
        if bare_alifs:
            logits = logits.copy()
            for h, p in self._folds:
                logits[bare_alifs, p] = np.maximum(logits[bare_alifs, p], logits[bare_alifs, h])
        # argmax takes the first maximum, so a tie goes to the lowest allowed id.
        masked = np.where(mask, logits, -np.inf)
        out = masked.argmax(-1)
        # A row where each allowed logit is -inf still gets an allowed class.
        dead = np.isneginf(masked.max(-1))
        out[dead] = mask[dead].argmax(-1)
        for i, c in fixed.items():
            out[i] = c
        return out

    def _allowed(self, classes, marks, letter) -> np.ndarray:
        letter = letter if letter in ALIFS else ""
        key = (frozenset(marks), self.allow_restoration, letter)
        if key not in self._masks:
            mask = np.zeros(len(classes), dtype=bool)
            mask[allowed_classes(classes, marks, self.allow_restoration, letter)] = True
            self._masks[key] = mask
        return self._masks[key]

    def diacritize(self, text: str) -> str:
        nfd = _nfd(text)
        bare, pred = self._predict(nfd)
        if not bare:
            return text
        return _render(nfd, bare, pred, self.i2a)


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

    def _logits(self, text: str):
        """The value head with the presence gate folded into class 0 (see :func:`_gated_logits`)."""
        bare = _bare(_nfd(text))
        if not bare:
            return bare, None
        gate, val = self._heads(bare)
        return bare, _gated_logits(val, gate)

    def _heads(self, bare: str):
        """(gate, value logits): True where the presence head puts a mark."""
        pres, val = self.sess.run(["presence", "value"], {"input": self._ids(bare)})
        return (1.0 / (1.0 + np.exp(-pres[0]))) > self.threshold, val[0]

    def _predict(self, nfd: str):
        bare = _bare(nfd)
        if not bare:
            return bare, None, None
        gate, logits = self._heads(bare)
        if not (self.preserve_orthography or self.respect_existing):
            return bare, gate, logits.argmax(-1)
        _, src_marks = source_marks(nfd, str)
        classes = self.classes
        for i, marks in enumerate(src_marks):
            if ((self.preserve_orthography and marks & _ORTHO_MARKS)
                    or (self.respect_existing and marks - _ORTHO_MARKS
                        and pinned_class(classes, marks) >= 0)):
                gate[i] = True
        return bare, gate, self._constrained_argmax(nfd, logits)

    def diacritize(self, text: str) -> str:
        nfd = _nfd(text)
        bare, gate, cls = self._predict(nfd)
        if not bare:
            return text
        return _render(nfd, bare, cls, self.i2a, gate)


# How far class 0 rises above the row maximum where the gate puts no mark. The
# stitched graph (tools/build_ensemble_v2v3_onnx.py) and the loom driver use the same value.
GATE_MARGIN = np.float32(1.0)


def _gated_logits(value, gate):
    """*value* logits ``[T, C]`` with class 0 set to ``v0 + relu(max - v0 + margin)``
    where *gate* is False, so the argmax there is class 0. The other classes keep
    their scores."""
    out = np.array(value, dtype=np.float32)
    closed = ~np.asarray(gate)
    boost = np.maximum(out.max(-1) - out[:, 0] + GATE_MARGIN, np.float32(0))
    out[closed, 0] += boost[closed]
    return out


def _kept_marks(nfd: str) -> list[str]:
    """Per base char of NFD text: the non-Arabic marks on it (é keeps its
    acute)."""
    kept = []
    for c in nfd:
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


def _render(nfd: str, bare: str, cls, i2a: dict, gate=None) -> str:
    """Recompose *bare* with one class per letter and the source's own
    non-Arabic marks, which *nfd* (the NFD source) holds. A letter whose *gate*
    is False gets no class."""
    out = []
    for i, (ch, kept, c) in enumerate(zip(bare, _kept_marks(nfd), cls)):
        out.append(ch + kept)
        if unicodedata.category(ch).startswith("L") and (gate is None or gate[i]):
            out.append(i2a[int(c)])
    return unicodedata.normalize("NFC", "".join(out))


class _StitchedEnsembleBackend(_RawiBackend):
    """rawi-v2 gate and rawi-v3 value head in one ONNX graph (see
    tools/build_ensemble_v2v3_onnx.py). The constraints mask its ``gated_logits``
    output before the argmax, as for the other rawi backends. A graph with no
    ``gated_logits`` (rawi-fasih) gives only the ``gated_cls`` decision, and the
    constraints project that decision instead."""

    def __init__(self, onnx_path: Path, vocab_path: Path, providers=None,
                 preserve_orthography: bool = True,
                 respect_existing: bool = True,
                 allow_restoration: bool = False) -> None:
        super().__init__(onnx_path, vocab_path, providers, preserve_orthography,
                         respect_existing, allow_restoration)
        self.has_logits = "gated_logits" in {o.name for o in self.sess.get_outputs()}

    def _run(self, bare: str):
        if not self.has_logits:
            raise NotImplementedError("has no gated_logits output in its ONNX file")
        return self.sess.run(["gated_logits"], {"input": self._ids(bare)})[0][0]

    def diacritize(self, text: str) -> str:
        if self.has_logits:
            return super().diacritize(text)
        nfd = _nfd(text)
        bare = _bare(nfd)
        if not bare:
            return text
        cls = list(self.sess.run(["gated_cls"], {"input": self._ids(bare)})[0][0])

        # The graph gives a decision, not logits, so the constraints project the
        # decided class instead of masking.
        if self.preserve_orthography or self.respect_existing:
            _, src_marks = source_marks(nfd, str)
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

        return _render(nfd, bare, cls, self.i2a)
