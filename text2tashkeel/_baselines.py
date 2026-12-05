"""Baseline backends: bilstm, libtashkeel, Shakkala and CATT.

bilstm: github.com/Z-Mahmood/arabic-diacritizer-public-release
libtashkeel: github.com/mush42/libtashkeel (Musharraf Omer)
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np

from text2tashkeel import _hub

# The Arabic tashkeel combining marks we strip from inputs (so the model always
# predicts from a bare skeleton). U+064B–U+0652 plus superscript alef U+0670.
_STRIP = {chr(c) for c in range(0x64B, 0x653)} | {"ٰ"}


def _strip(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in _STRIP)


def _is_arabic_letter(c: str) -> bool:
    return "ء" <= c <= "ي"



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
        self.sess = _hub._session(onnx_path, providers)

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
        self.sess = _hub._session(onnx_path, providers)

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
        self.sess = _hub._session(onnx_path, providers)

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
        self.sess = _hub._session(onnx_path, providers)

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
        self.enc = _hub._session(onnx_path, providers)
        self.dec = _hub._session(self.decoder_path, providers)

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
