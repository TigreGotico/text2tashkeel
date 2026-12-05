"""The rawi backends: single head (V1, V2), two heads (V3) and the stitched ensemble."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np

from text2tashkeel import _hub
from text2tashkeel.orthography import ORTHOGRAPHIC_MARKS as _ORTHO_MARKS

class _RawiBackend:
    """Port of rawi's notebook decode. Key quirks vs the others:

    * Normalization is **NFD** (so أ → ا + hamza) with Unicode 'So' (symbol)
      characters dropped; the input is the NFD base sequence with all
      combining marks (category Mn) removed.
    * Diacritic *classes* therefore include hamza / superscript-alef, i.e. rawi
      restores those as part of "diacritization". Output is recomposed to NFC.
    * Marks are applied only to letters (Unicode L*); whitespace/punctuation are
      preserved untouched.
    """

    def __init__(self, onnx_path: Path, vocab_path: Path, providers=None,
                 preserve_orthography: bool = True,
                 respect_existing: bool = True,
                 allow_restoration: bool = False) -> None:
        v = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.c2i = dict(v["char_to_idx"])
        self.i2d = {i: s for s, i in dict(v["diac_to_idx"]).items()}
        self.i2a = _arabic_classes(self.i2d)
        self.unk = self.c2i.get("<UNK>", 1)
        self.sess = _hub._session(onnx_path, providers)
        # Constrained decoding — see text2tashkeel/orthography.py. The classes
        # that contradict the text are removed BEFORE the argmax, so a letter
        # cannot be rewritten and a human's marks cannot be overwritten.
        self.preserve_orthography = preserve_orthography
        self.respect_existing = respect_existing
        self.allow_restoration = allow_restoration

    @staticmethod
    def _normalize(text: str) -> str:
        return unicodedata.normalize("NFD", text)

    def _logits(self, text: str):
        """Return (bare_chars, logits[T, C]) on the NFD base sequence.

        The raw distribution, before any decision is taken. A caller that knows
        something the model does not — that this alif is written with a madda,
        that this letter already carries a human's fatḥa — can mask the classes
        that contradict it and take the argmax of what remains. That is a
        different and strictly better thing than correcting the model's output
        after the fact, because a masked class can never be chosen at all.
        """
        bare = "".join(
            c for c in self._normalize(text) if unicodedata.category(c) != "Mn"
        )
        if not bare:
            return bare, None
        ids = np.array([[self.c2i.get(c, self.unk) for c in bare]], dtype=np.int64)
        return bare, self.sess.run(["output"], {"input": ids})[0][0]

    def _predict(self, text: str):
        """Return (bare_chars, predicted_class_per_char) on the NFD base seq.

        Unconstrained this is a plain argmax. With the orthography constraints on
        (the default) the classes that contradict the source are masked out first,
        so the model chooses the best reading that the *writing permits* rather
        than the best reading full stop.
        """
        bare, logits = self._logits(text)
        if logits is None:
            return bare, None
        if not (self.preserve_orthography or self.respect_existing):
            return bare, logits.argmax(-1)
        return bare, self._constrained_argmax(text, bare, logits)

    def _constrained_argmax(self, text: str, bare: str, logits):
        from text2tashkeel.orthography import (
            allowed_classes, pinned_class, source_marks,
        )
        src_bare, src_marks = source_marks(text, self._normalize)
        if src_bare != bare or len(src_marks) != len(bare):
            # The decompositions disagree, so a mask built from one cannot be
            # trusted against the other. Decide unconstrained rather than guess.
            return logits.argmax(-1)

        classes = self.classes
        out = np.empty(len(bare), dtype=np.int64)
        for i, ch in enumerate(bare):
            if not unicodedata.category(ch).startswith("L"):
                out[i] = 0
                continue
            marks = src_marks[i]
            if self.respect_existing and (marks - _ORTHO_MARKS):
                # The writing already says it. Pin to exactly what is written.
                pin = pinned_class(classes, marks)
                if pin >= 0:
                    out[i] = pin
                    continue
            if self.preserve_orthography:
                allowed = allowed_classes(classes, marks, self.allow_restoration)
            else:
                allowed = range(len(classes))
            row = logits[i]
            out[i] = max(allowed, key=lambda j: row[j]) if allowed else 0
        return out

    @property
    def classes(self):
        """The diacritic class strings, indexed by class id."""
        return [self.i2d[i] for i in range(len(self.i2d))]

    def decode(self, bare: str, pred) -> str:
        """Recompose *bare* with one predicted class per character."""
        out = "".join(
            ch + (self.i2d[int(p)] if unicodedata.category(ch).startswith("L") else "")
            for ch, p in zip(bare, pred)
        )
        return unicodedata.normalize("NFC", out)

    def mark_mask(self, text: str) -> np.ndarray:
        """Per base char: True where this position gets a mark (class != 0).
        Lets a rawi model serve as an ensemble *gate* without rebuilding/parsing
        the output string. Both rawi V1/V2 share the NFD base sequence, so the
        mask index-aligns with another rawi backend's `_predict`."""
        _, pred = self._predict(text)
        return pred != 0 if pred is not None else np.zeros(0, dtype=bool)

    def diacritize(self, text: str) -> str:
        bare, pred = self._predict(text)
        if not bare:
            return text
        return _render(text, bare, pred, self.i2a)


# ── rawi V3 (two-head gated) ─────────────────────────────────────────────────
class _RawiV3Backend:
    """rawi V3 — one network that internalizes the gate. A shared BiLSTM feeds a
    *presence head* (1 logit → sigmoid: does this letter carry a mark? = WHERE) and
    a *value head* (75 logits → argmax: which mark? = WHICH). A mark is applied only
    where presence > threshold. Same NFD vocab as V2 (reused). See docs/09 §9.11."""

    def __init__(self, onnx_path: Path, vocab_path: Path, threshold: float = 0.5,
                 providers=None) -> None:
        v = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.c2i = dict(v["char_to_idx"])
        self.i2d = {i: s for s, i in dict(v["diac_to_idx"]).items()}
        self.i2a = _arabic_classes(self.i2d)
        self.unk = self.c2i.get("<UNK>", 1)
        self.threshold = threshold
        self.sess = _hub._session(onnx_path, providers)

    def _predict(self, text: str):
        bare = "".join(
            c for c in _RawiBackend._normalize(text)
            if unicodedata.category(c) != "Mn"
        )
        if not bare:
            return bare, None, None
        ids = np.array([[self.c2i.get(c, self.unk) for c in bare]], dtype=np.int64)
        pres, val = self.sess.run(["presence", "value"], {"input": ids})
        gate = (1.0 / (1.0 + np.exp(-pres[0]))) > self.threshold
        return bare, gate, val[0].argmax(-1)

    def mark_mask(self, text: str) -> np.ndarray:
        """Presence gate as a bool mask — lets V3 act as an ensemble gate too."""
        _, gate, _ = self._predict(text)
        return gate if gate is not None else np.zeros(0, dtype=bool)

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
    return "\u0610" <= c <= "\u06ff"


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



# ── stitched single-ONNX ensemble ────────────────────────────────────────────
class _StitchedEnsembleBackend:
    """The flagship gated ensemble as ONE ONNX graph: rawi-v2 gates WHERE and
    rawi-v3's value head supplies WHICH, with the gating math folded in (see
    tools/build_ensemble_v2v3_onnx.py). One `session.run` instead of two. With
    the constraints off, the output equals the Python ensemble of the same
    models. With the default constraints it differs, because the Python
    ensemble's gate decodes under the constraints and the gate inside this
    graph does not. Input = NFD-bare char ids;
    output `gated_cls` = one diacritic-class id per position (0 = no mark)."""

    def __init__(self, onnx_path: Path, vocab_path: Path, providers=None,
                 preserve_orthography: bool = True,
                 respect_existing: bool = True,
                 allow_restoration: bool = False) -> None:
        v = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.c2i = dict(v["char_to_idx"])
        self.i2d = {i: s for s, i in dict(v["diac_to_idx"]).items()}
        self.i2a = _arabic_classes(self.i2d)
        self.unk = self.c2i.get("<UNK>", 1)
        self.sess = _hub._session(onnx_path, providers)
        self.preserve_orthography = preserve_orthography
        self.respect_existing = respect_existing
        self.allow_restoration = allow_restoration

    @property
    def classes(self):
        return [self.i2d[i] for i in range(len(self.i2d))]

    def diacritize(self, text: str) -> str:
        bare = "".join(
            c for c in _RawiBackend._normalize(text)
            if unicodedata.category(c) != "Mn"
        )
        if not bare:
            return text
        ids = np.array([[self.c2i.get(c, self.unk) for c in bare]], dtype=np.int64)
        cls = list(self.sess.run(["gated_cls"], {"input": ids})[0][0])

        # The gating is folded into the graph, so there is no distribution left
        # to mask — only a decision. A decision is still a class, though, and a
        # class factors into the marks the writing fixed and the vowel the model
        # was actually asked about. Keep the second, correct the first.
        if self.preserve_orthography or self.respect_existing:
            from text2tashkeel.orthography import (
                ORTHOGRAPHIC_MARKS, pinned_class, project_class, source_marks,
            )
            src_bare, src_marks = source_marks(text, _RawiBackend._normalize)
            if src_bare == bare and len(src_marks) == len(bare):
                classes = self.classes
                for i, ch in enumerate(bare):
                    if not unicodedata.category(ch).startswith("L"):
                        continue
                    marks = src_marks[i]
                    if self.respect_existing and (marks - ORTHOGRAPHIC_MARKS):
                        pin = pinned_class(classes, marks)
                        if pin >= 0:
                            cls[i] = pin
                            continue
                    if self.preserve_orthography:
                        cls[i] = project_class(
                            classes, int(cls[i]), marks, self.allow_restoration)

        return _render(text, bare, cls, self.i2a)
