"""Model backends. One class per architecture, each replicating its source's
exact pre/post-processing in pure Python. No dependencies beyond numpy +
onnxruntime; vocabularies live in models/ as small JSON (or inline below).

Backends
--------
bilstm        — BiLSTM + Bahdanau attention, 15 classes, char vocab of 54.
                Source: github.com/Z-Mahmood/arabic-diacritizer-public-release
rawi          — BiLSTM, 73 classes (rich combos), full char vocab.
                Source: huggingface.co/TigreGotico/rawi
libtashkeel   — char+hint encoder, 15 targets, length-masked.
                Source: github.com/mush42/libtashkeel (Musharraf Omer)
barq          — native library (statistical decoder + quantized neural model).
                Source: github.com/PlanetBlindTech/barq (GPL-3.0), see _external.py

Every backend exposes `.diacritize(text) -> str`.
"""

from __future__ import annotations

import copy
import json
import os
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from text2tashkeel import _external

_MODELS_DIR = Path(__file__).parent / "models"

# The wheel bundles the INT8 models and the stitched flagship (small, offline by
# default). The fp32 weights of the rawi family live in their own Hugging Face
# repos and are fetched on first use when `huggingface_hub` is installed
# (`pip install text2tashkeel[hf]`). Vocab/maps JSON are always bundled. Map a
# local filename → (hf_repo_id, remote_filename) for the files we host on HF.
_HF_SOURCES = {
    "rawi.onnx":          ("TigreGotico/rawi",                   "diacritization_model_lstm.onnx"),
    "rawi_v2.onnx":       ("TigreGotico/rawi-v2",                "rawi_v2.onnx"),
    "rawi_v3.onnx":       ("TigreGotico/rawi-v3",                "rawi_v3.onnx"),
    "rawi_ensemble.onnx": ("TigreGotico/rawi-ensemble",         "rawi_ensemble.onnx"),
    "bilstm.onnx":        ("TigreGotico/bilstm-diacritizer",     "bilstm.onnx"),
    "libtashkeel.onnx":   ("TigreGotico/libtashkeel-diacritizer", "libtashkeel.onnx"),
    # third-party baselines (re-exported, not bundled — fetched on first use)
    "shakkala.onnx":          ("TigreGotico/shakkala-diacritizer", "shakkala_v3.onnx"),
    "shakkala.int8.onnx":     ("TigreGotico/shakkala-diacritizer", "shakkala_v3.int8.onnx"),
    "shakkala.in_vocab.json": ("TigreGotico/shakkala-diacritizer", "input_vocab_to_int.json"),
    "shakkala.out_vocab.json":("TigreGotico/shakkala-diacritizer", "output_int_to_vocab.json"),
    "catt.onnx":              ("TigreGotico/catt-diacritizer",     "catt_eo.onnx"),
    "catt.int8.onnx":         ("TigreGotico/catt-diacritizer",     "catt_eo.int8.onnx"),
    "catt_ed_encoder.onnx":        ("TigreGotico/catt-diacritizer", "catt_ed_encoder.onnx"),
    "catt_ed_encoder.int8.onnx":   ("TigreGotico/catt-diacritizer", "catt_ed_encoder.int8.onnx"),
    "catt_ed_decoder.onnx":        ("TigreGotico/catt-diacritizer", "catt_ed_decoder.onnx"),
    "catt_ed_decoder.int8.onnx":   ("TigreGotico/catt-diacritizer", "catt_ed_decoder.int8.onnx"),
}


def _model_path(filename: str) -> str:
    """Resolve a model file: bundled in the wheel if present, else downloaded (and
    cached) from its Hugging Face repo. Raises a clear, actionable error otherwise.

    To use a model trained on your own corpus, see `register_model()` — you point at
    your own ONNX + vocab and never touch this resolver."""
    local = _MODELS_DIR / filename
    if local.exists():
        return str(local)
    src = _HF_SOURCES.get(filename)
    if src is None:
        raise FileNotFoundError(
            f"{filename!r} is not bundled and has no Hugging Face source. The wheel "
            f"ships the INT8 models and the stitched flagship; this fp32 weight is "
            f"not hosted. Use its INT8 variant, or load your own file with "
            f"text2tashkeel.register_model(...)."
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        repo, remote = src
        raise FileNotFoundError(
            f"{filename!r} is not bundled in the wheel (only the INT8 models and the "
            f"stitched flagship ship inside it, to keep it small). Install the "
            f"download extra to fetch it automatically:\n"
            f"    pip install text2tashkeel[hf]\n"
            f"or download {remote!r} from https://huggingface.co/{repo}"
        ) from None
    repo, remote = src
    return hf_hub_download(repo, remote)


def _session(onnx_path, providers):
    """Build an InferenceSession, honoring TT_ORT_THREADS (set it to 1 when you
    parallelize with your own process pool, to avoid thread oversubscription)."""
    opts = ort.SessionOptions()
    threads = os.environ.get("TT_ORT_THREADS")
    if threads:
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = int(threads)
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=_providers(providers)
    )

# The Arabic tashkeel combining marks we strip from inputs (so the model always
# predicts from a bare skeleton). U+064B–U+0652 plus superscript alef U+0670.
_STRIP = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}


def _strip(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in _STRIP)


def _is_arabic_letter(c: str) -> bool:
    return "ء" <= c <= "ي"


def _providers(p):
    return p or ["CPUExecutionProvider"]


# ── bilstm ─────────────────────────────────────────────────────────────────
# Vocab + label map are inlined (they are the trained tokenizer; a mismatch
# would silently corrupt every prediction — see tests/test_vocab.py).
_BILSTM_LETTERS = "ءآأؤإئابةتثجحخدذرزسشصضطظعغ" "ـفقكلمنهوي"
_BILSTM_PUNCT = " .,،؛:؟!()-\"'\n"
_BILSTM_UNK = 1
_BILSTM_C2I = {c: 4 + i for i, c in enumerate(_BILSTM_LETTERS)}
_BILSTM_C2I.update(
    {c: 4 + len(_BILSTM_LETTERS) + i for i, c in enumerate(_BILSTM_PUNCT)}
)
_F, _D, _K, _SU = "َ", "ُ", "ِ", "ْ"
_SH = "ّ"
_FN, _DN, _KN = "ً", "ٌ", "ٍ"
_BILSTM_ID2LABEL = {
    0: "", 1: _F, 2: _D, 3: _K, 4: _SU, 5: _SH, 6: _FN, 7: _DN, 8: _KN,
    9: _SH + _F, 10: _SH + _D, 11: _SH + _K,
    12: _SH + _FN, 13: _SH + _DN, 14: _SH + _KN,
}


def _windows(s: str, size: int):
    """(start, end) spans that cover *s* in order, each at most *size* long and
    each cut after its last white space; a span with no white space is cut at *size*."""
    start = 0
    while len(s) - start > size:
        end = next((i + 1 for i in range(start + size - 1, start, -1) if s[i].isspace()), start + size)
        yield start, end
        start = end
    yield start, len(s)


class _BilstmBackend:
    # The attention memory of the model grows with the square of the input length,
    # so a longer input runs in cores, each with context on both sides.
    _WINDOW = 400
    _CORE, _CONTEXT = 300, 100

    def __init__(self, onnx_path: Path, providers=None) -> None:
        self.sess = _session(onnx_path, providers)

    def _run(self, s: str):
        ids = np.array([[_BILSTM_C2I.get(c, _BILSTM_UNK) for c in s]], dtype=np.int64)
        return self.sess.run(["logits"], {"input_ids": ids})[0][0].argmax(-1)

    def _predict(self, text: str):
        """Return (stripped_text, predicted_class_per_char)."""
        s = _strip(text)
        if not s:
            return s, None
        if len(s) <= self._WINDOW:
            return s, self._run(s)
        preds = []
        for a, b in _windows(s, self._CORE):
            lo, hi = a - self._CONTEXT, b + self._CONTEXT
            ca = 0 if lo <= 0 else next((i + 1 for i in range(lo, a) if s[i].isspace()), a)
            cb = len(s) if hi >= len(s) else next((i + 1 for i in range(hi - 1, b - 1, -1) if s[i].isspace()), b)
            preds.append(self._run(s[ca:cb])[a - ca:b - ca])
        return s, np.concatenate(preds)

    def mark_mask(self, text: str) -> np.ndarray:
        """Per base char: True if this position gets a mark (class != 0). Used as
        a gate — equivalent to _marks_of(diacritize(text)) but without building or
        re-parsing the output string."""
        _, cls = self._predict(text)
        return cls != 0 if cls is not None else np.zeros(0, dtype=bool)

    def diacritize(self, text: str) -> str:
        s, pred = self._predict(text)
        if not s:
            return s
        out = "".join(ch + _BILSTM_ID2LABEL[int(p)] for ch, p in zip(s, pred))
        return unicodedata.normalize("NFC", out)


# ── rawi ───────────────────────────────────────────────────────────────────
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
        self.sess = _session(onnx_path, providers)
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
        self.sess = _session(onnx_path, providers)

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


# ── libtashkeel ────────────────────────────────────────────────────────────
class _LibtashkeelBackend:
    """Port of mush42/libtashkeel's pure-prediction path (no hints, no taskeen)."""

    _NUMERALS = set("0123456789٠١٢٣٤٥٦٧٨٩")
    _DIAC = {chr(c) for c in (1618, 1617, 1614, 1615, 1616, 1611, 1612, 1613)}

    def __init__(self, onnx_path: Path, maps_path: Path, providers=None) -> None:
        m = json.loads(Path(maps_path).read_text(encoding="utf-8"))
        self.inmap = m["input"]
        self.hintmap = m["hint"]
        self.id2target = {v: k for k, v in m["target"].items()}
        self.pad_id = self.inmap["_"]
        self.sess = _session(onnx_path, providers)

    def _to_valid(self, text: str):
        valid, removed = [], set()
        for c in text:
            if c in self.inmap or c in self._DIAC:
                valid.append(c)
            elif c in self._NUMERALS:
                valid.append("#")
            else:
                removed.add(c)
        return "".join(valid), removed

    def _split_chars_diac(self, text: str):
        text = text.lstrip("".join(self._DIAC))
        clean, diac, pend = [], [], ""
        for c in list(text) + [" "]:
            if c in self._DIAC:
                pend += c
            else:
                clean.append(c)
                diac.append(pend)
                pend = ""
        clean.pop()
        diac.pop(0)
        diac = [d if d in self.hintmap else "" for d in diac]
        return "".join(clean), diac

    def diacritize(self, text: str) -> str:
        text = _strip(text)  # unified "from scratch" semantics; hints unused
        valid, removed = self._to_valid(text)
        clean, hints = self._split_chars_diac(valid)
        if not clean:
            return text
        ci = np.array([[self.inmap[c] for c in clean]], dtype=np.int64)
        di = np.array([[self.hintmap[h] for h in hints]], dtype=np.int64)
        il = np.array([len(clean)], dtype=np.int64)
        pred = self.sess.run(
            ["predictions"],
            {"char_inputs": ci, "diac_inputs": di, "input_lengths": il},
        )[0][0]
        diacs = [self.id2target[int(p)] for p in pred if int(p) != self.pad_id]
        out, it = [], iter(diacs)
        for c in text:
            if c in self._DIAC:
                continue
            if c in removed:
                out.append(c)
            else:
                out.append(c + next(it, ""))
        return unicodedata.normalize("NFC", "".join(out))

    def mark_mask(self, text: str) -> np.ndarray:
        """Per base char of the stripped text: True if it gets a mark. Used as a
        gate — equivalent to _marks_of(diacritize(text)) without building/normalizing
        the output string. (id2target is "" exactly when no mark is placed.)"""
        text = _strip(text)
        valid, removed = self._to_valid(text)
        clean, hints = self._split_chars_diac(valid)
        if not clean:
            return np.zeros(sum(1 for c in text if c not in self._DIAC), dtype=bool)
        ci = np.array([[self.inmap[c] for c in clean]], dtype=np.int64)
        di = np.array([[self.hintmap[h] for h in hints]], dtype=np.int64)
        il = np.array([len(clean)], dtype=np.int64)
        pred = self.sess.run(
            ["predictions"],
            {"char_inputs": ci, "diac_inputs": di, "input_lengths": il},
        )[0][0]
        marks = (self.id2target[int(p)] != "" for p in pred if int(p) != self.pad_id)
        flags, it = [], marks
        for c in text:
            if c in self._DIAC:
                continue
            flags.append(False if c in removed else next(it, False))
        return np.array(flags, dtype=bool)


# ── ensemble: agreement gating ──────────────────────────────────────────────
_MARK_SET = {chr(c) for c in range(0x64B, 0x653)}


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
        self.gates = [build_backend(g, providers) for g in gates]
        self.value = build_backend(value, providers)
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
        self.sess = _session(onnx_path, providers)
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


# ── shakkala (third-party baseline) ──────────────────────────────────────────
class _ShakkalaBackend:
    """Ahmad Barqawi's Shakkala v3, re-exported to ONNX (MIT). Fixed 315-length: the
    input is char-id-padded to 315 and the model emits one of 28 harakat classes per
    position. Input longer than 315 characters is diacritized up to the limit and the
    tail returned bare. See TigreGotico/shakkala-diacritizer."""

    _MAXLEN = 315

    def __init__(self, onnx_path: Path, in_vocab_path, out_vocab_path, providers=None) -> None:
        self.i2v = json.loads(Path(in_vocab_path).read_text(encoding="utf-8"))
        out = json.loads(Path(out_vocab_path).read_text(encoding="utf-8"))
        self.o2v = {int(k): v for k, v in out.items()}
        self.unk = self.i2v["<UNK>"]
        self.sess = _session(onnx_path, providers)

    def diacritize(self, text: str) -> str:
        s = _strip(text)
        if not s:
            return text
        n = min(len(s), self._MAXLEN)
        ids = [self.i2v.get(c, self.unk) for c in s[:n]] + [0] * (self._MAXLEN - n)
        name = self.sess.get_inputs()[0].name
        logits = self.sess.run(None, {name: np.array([ids], dtype=np.float32)})[0][0]
        har = [self.o2v[int(a)] for a in logits.argmax(-1) if self.o2v[int(a)] != "<PAD>"]
        har += [""] * (n - len(har))
        out = "".join(c + ("" if h in ("<UNK>", "ـ") else h) for c, h in zip(s[:n], har))
        return unicodedata.normalize("NFC", out + s[n:])


# ── CATT (third-party baseline) ──────────────────────────────────────────────
class _CattBackend:
    """Abjad AI's encoder-only CATT (Apache-2.0), with the transformer encoder and its
    non-autoregressive classifier head stitched into one ONNX. Buckwalter-tokenized;
    emits one of 18 tashkeel tags per character. The tokenizer is vendored
    (``text2tashkeel._vendor.catt``). See TigreGotico/catt-diacritizer.

    The tokenizer drops each character it does not know, so the model sees only
    the words (runs of letters it knows) joined by single spaces, and the marks
    go back into the input text at the letter positions."""

    # The position table of the model has 1024 rows.
    _CHUNK = 500
    _MODEL_CHAR = {"ٱ": "ا"}

    def __init__(self, onnx_path: Path, providers=None) -> None:
        from text2tashkeel._vendor.catt import TashkeelTokenizer
        from text2tashkeel._vendor.catt.bw2ar import uni2buck
        self.tok = TashkeelTokenizer()
        self.known = {c for c, bw in uni2buck.items()
                      if "\u0621" <= c <= "\u064a" and bw in self.tok.letters_map} | set(self._MODEL_CHAR)
        self.pad = self.tok.letters_map["<PAD>"]
        self.space = self.tok.letters_map[" "]
        self.nt = self.tok.tashkeel_map[self.tok.no_tashkeel_tag]
        self._open(onnx_path, providers)

    def _open(self, onnx_path, providers):
        self.sess = _session(onnx_path, providers)

    def diacritize(self, text: str) -> str:
        s = _strip(text)
        words, start = [], None                       # (start, end) of each run of known letters
        for i, c in enumerate(s + " "):
            if c in self.known:
                start = i if start is None else start
            elif start is not None:
                words.append((start, i))
                start = None
        marks = {}                                    # position in s -> marks after that letter
        chunk, size = [], 0
        for a, b in [(k, min(k + self._CHUNK, b)) for a, b in words for k in range(a, b, self._CHUNK)]:
            if chunk and size + 1 + b - a > self._CHUNK:
                self._mark(s, chunk, marks)
                chunk, size = [], 0
            chunk.append((a, b))
            size += b - a + (1 if size else 0)
        if chunk:
            self._mark(s, chunk, marks)
        return unicodedata.normalize("NFC", "".join(c + marks.get(i, "") for i, c in enumerate(s)))

    def _mark(self, s, chunk, marks):
        positions = [i for a, b in chunk for i in [None, *range(a, b)]][1:]   # None is a space
        model_in = "".join(" " if i is None else self._MODEL_CHAR.get(s[i], s[i]) for i in positions)
        out = iter(self._run(model_in))
        k = -1
        for c in out:
            if "\u064b" <= c <= "\u0652":
                if positions[k] is not None:
                    marks[positions[k]] = marks.get(positions[k], "") + c
            else:
                k += 1

    def _run(self, s: str) -> str:
        input_ids, _ = self.tok.encode(s, test_match=False)
        core = input_ids[1:-1]                                         # drop <BOS>/<EOS> before the model
        src = core[None, :].astype(np.int64)                          # (1, T)
        keep = src != self.pad
        src_mask = keep[:, None, :, None] & keep[:, None, None, :]     # (1, 1, T, T)
        logits = self.sess.run(None, {"src": src, "src_mask": src_mask})[0][0]
        pred = logits.argmax(-1)
        pred[core == self.space] = self.nt
        # decode() takes the BOS/EOS-wrapped ids for the letters and the per-letter tags
        return self.tok.decode([input_ids], [pred])[0]


# ── CATT encoder-decoder (autoregressive, out of tier) ───────────────────────
class _CattEDBackend(_CattBackend):
    """CATT's encoder-*decoder* variant — autoregressive (the decoder is run once per
    output position, feeding back its own tags with a causal mask), so it ships as two
    ONNX (encoder + decoder), not a stitched single graph, and is far slower than the
    encoder-only `catt`. Provided for completeness. See TigreGotico/catt-diacritizer."""

    # The decode time grows with the square of the length.
    _CHUNK = 150

    def __init__(self, encoder_path: Path, decoder_path: Path, providers=None) -> None:
        self.decoder_path = decoder_path
        super().__init__(encoder_path, providers)
        self.src_pad = self.pad
        self.trg_pad = self.tok.tashkeel_map["<PAD>"]
        self.bos = self.tok.tashkeel_map["<BOS>"]

    def _open(self, onnx_path, providers):
        self.enc = _session(onnx_path, providers)
        self.dec = _session(self.decoder_path, providers)

    @staticmethod
    def _pad_mask(q, k, qp, kp):
        return (q != qp)[:, None, :, None] & (k != kp)[:, None, None, :]

    def _run(self, s: str) -> str:
        input_ids, _ = self.tok.encode(s, test_match=False)
        src = input_ids[None, :].astype(np.int64)
        enc_src = self.enc.run(None, {"src": src,
                                      "src_mask": self._pad_mask(src, src, self.src_pad, self.src_pad)})[0]
        trg = np.array([[self.bos]], dtype=np.int64)
        for _ in range(src.shape[1] - 1):
            causal = np.tril(np.ones((trg.shape[1], trg.shape[1]))).astype(bool)
            trg_mask = self._pad_mask(trg, trg, self.trg_pad, self.trg_pad) & causal
            src_trg_mask = self._pad_mask(trg, src, self.trg_pad, self.src_pad)
            preds = self.dec.run(None, {"trg": trg, "enc_src": enc_src,
                                        "trg_mask": trg_mask, "src_trg_mask": src_trg_mask})[0]
            trg = np.concatenate([trg, preds[:, -1, :].argmax(-1)[:, None]], axis=1)
            trg[src[:, :trg.shape[1]] == self.space] = self.nt
        return self.tok.decode([input_ids], [trg[0]])[0]


# ── registry ───────────────────────────────────────────────────────────────
_REGISTRY = {
    "bilstm": lambda p: _BilstmBackend(_model_path("bilstm.onnx"), p),
    "bilstm-int8": lambda p: _BilstmBackend(_model_path("bilstm.int8.onnx"), p),
    "rawi": lambda p: _RawiBackend(
        _model_path("rawi.onnx"), _model_path("rawi.vocab.json"), p
    ),
    # INT8-quantized rawi — essentially lossless (rawi has no attention), ~2.5 MB
    "rawi-int8": lambda p: _RawiBackend(
        _model_path("rawi.int8.onnx"), _model_path("rawi.vocab.json"), p
    ),
    # rawi V2 — same architecture, retrained with the V1 over-marking bug fixed
    # (pad with -100, default ignore_index); usable standalone, unlike V1.
    "rawi-v2": lambda p: _RawiBackend(
        _model_path("rawi_v2.onnx"), _model_path("rawi_v2.vocab.json"), p
    ),
    "rawi-v2-int8": lambda p: _RawiBackend(
        _model_path("rawi_v2.int8.onnx"), _model_path("rawi_v2.vocab.json"), p
    ),
    # rawi V3 — two-head gated model (presence + value heads in one network),
    # shares V2's vocab. Internalizes the rawi-v2+rawi gating into a single pass.
    "rawi-v3": lambda p: _RawiV3Backend(
        _model_path("rawi_v3.onnx"), _model_path("rawi_v2.vocab.json"), 0.5, p
    ),
    "rawi-v3-int8": lambda p: _RawiV3Backend(
        _model_path("rawi_v3.int8.onnx"), _model_path("rawi_v2.vocab.json"), 0.5, p
    ),
    "libtashkeel": lambda p: _LibtashkeelBackend(
        _model_path("libtashkeel.onnx"), _model_path("libtashkeel.maps.json"), p
    ),
    # ── third-party baselines (fetched from HF, not bundled) ────────────────
    "shakkala": lambda p: _ShakkalaBackend(
        _model_path("shakkala.onnx"), _model_path("shakkala.in_vocab.json"),
        _model_path("shakkala.out_vocab.json"), p
    ),
    "shakkala-int8": lambda p: _ShakkalaBackend(
        _model_path("shakkala.int8.onnx"), _model_path("shakkala.in_vocab.json"),
        _model_path("shakkala.out_vocab.json"), p
    ),
    "catt": lambda p: _CattBackend(_model_path("catt.onnx"), p),
    "catt-int8": lambda p: _CattBackend(_model_path("catt.int8.onnx"), p),
    # CATT encoder-decoder — autoregressive, out of tier, two ONNX (slow)
    "catt-ed": lambda p: _CattEDBackend(
        _model_path("catt_ed_encoder.onnx"), _model_path("catt_ed_decoder.onnx"), p),
    "catt-ed-int8": lambda p: _CattEDBackend(
        _model_path("catt_ed_encoder.int8.onnx"), _model_path("catt_ed_decoder.int8.onnx"), p),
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
        _model_path("rawi_ensemble.int8.onnx"), _model_path("rawi_v2.vocab.json"), p
    ),
    # Third-party, GPL-3.0, downloaded on first use (text2tashkeel/_external.py).
    # rawi-fasih is rawi-v3 fine-tuned for the Fasih voices; it keeps the rawi vocab
    # and the `gated_cls` output of the stitched ensemble.
    "rawi-fasih": lambda p: _StitchedEnsembleBackend(
        _external.fetch("rawi_fasih.onnx"), _model_path("rawi_v2.vocab.json"), p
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
