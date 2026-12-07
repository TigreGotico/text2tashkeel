"""Write the golden file of the rawi-ensemble logits contract: tests/data/logits_golden.json.

    python tools/build_logits_golden.py

For each input, the file gives the input ids and, for each character, the argmax class of
`gated_logits` with no mask and with each mask mode, for two references:

* `int8`: the stitched file in the wheel (`Diacritizer("rawi-ensemble").logits`);
* `fp32`: the same rule on the fp32 members `rawi_v2.onnx` and `rawi_v3.onnx`, the ONNX
  exports of the PyTorch checkpoints that `tools/loom/export_rawi_loom.py` reads.

The inputs are sentences of benchmarks/data/clartts-test.txt (bare, partly marked, fully
marked) and the edge cases in EDGE_CASES. Every value in the file is an integer. A character
whose best two candidate logits are within TIE gets -1: the test does not check it.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from text2tashkeel import Diacritizer, allowed_classes, pinned_class, source_marks
from text2tashkeel._hub import HubFile, _model_path, _session
from text2tashkeel._rawi import _gated_logits
from text2tashkeel.orthography import ORTHOGRAPHIC_MARKS, VOCALIC_MARKS, hamza_folds

ROOT = Path(__file__).parents[1]
OUT = ROOT / "tests/data/logits_golden.json"

# int8 kernels differ between CPUs by about 0.01; a closer top-2 can flip the argmax.
TIE = 0.05

# Mask modes: (preserve_orthography, respect_existing, allow_restoration).
MODES = {
    "none": (False, False, False),
    "default": (True, True, False),
    "allow_restoration": (True, True, True),
    "no_orthography": (False, True, False),
}

EDGE_CASES = [
    "",
    " ",
    "ـ",
    "كتـــاب",
    "كَتـــابٌ",
    "123 كتاب 456",
    "٣ كتب و٤ أقلام",
    "۱۲۳",
    "مرحبا Hello",
    "café قهوة",
    "naïve",
    "ABC",
    "آمن آمَنَ",
    "أُمّ إِلى ؤ ئ ء",
    "إٔ",
    "آٔ",
    "َ",
    "َكتب",
    "قال: «نعم»؛ ثم ذهب.",
    "؟!",
    "پ چ ژ گ",
    "ﷲ",
    "ﻻ",
    "😀 سلام",
    "áَ",
    "ب́",
    "كِتَابٌ",
    "مُدَرِّسَةٌ",
    "إن الله",
    "اني اعلم ان الله",
    "\t\n",
]


def _pick(row, candidates) -> int:
    """The best candidate (the lowest id on a tie), or -1 when the best two are within TIE."""
    ranked = sorted(candidates, key=lambda j: (-row[j], j))
    if len(ranked) > 1 and row[ranked[0]] - row[ranked[1]] < TIE:
        return -1
    return int(ranked[0])


def masked_argmax(text: str, logits, classes, preserve: bool, respect: bool, restore: bool) -> list[int]:
    """The class of each character of the NFD text without its marks, under the constraints."""
    if not (preserve or respect):
        return [_pick(row, range(len(row))) for row in logits]
    bare, marks = source_marks(unicodedata.normalize("NFD", text), str)
    folds = hamza_folds(classes)
    out = []
    for row, ch, here in zip(logits, bare, marks):
        if not unicodedata.category(ch).startswith("L"):
            out.append(0)
            continue
        pin = pinned_class(classes, here) if respect and here - ORTHOGRAPHIC_MARKS else -1
        if pin >= 0:
            out.append(pin)
        elif preserve:
            allowed = allowed_classes(classes, here, restore, ch)
            if ch == "ا" and not restore and not here & ORTHOGRAPHIC_MARKS:
                row = row.copy()
                for h, q in folds:
                    row[q] = max(row[q], row[h])
            out.append(_pick(row, allowed) if allowed else 0)
        else:
            out.append(_pick(row, range(len(row))))
    return out


def _strip(text: str, keep) -> str:
    """*text* without its vocalic marks, except on the words where keep(index) is True."""
    words = text.split(" ")
    return " ".join(w if keep(i) else "".join(c for c in unicodedata.normalize("NFD", w)
                                             if c not in VOCALIC_MARKS)
                    for i, w in enumerate(words))


def inputs() -> list[str]:
    lines = [l for l in (ROOT / "benchmarks/data/clartts-test.txt").read_text("utf-8").splitlines()
             if 0 < len(l) <= 120]
    bare = [_strip(l, lambda i: False) for l in lines[0:60]]
    partly = [_strip(l, lambda i: i % 2 == 1) for l in lines[60:120]]
    full = lines[120:170]
    return bare + partly + full + EDGE_CASES


def main() -> None:
    model = Diacritizer("rawi-ensemble")
    backend = model._load()
    classes = backend.classes
    v2 = _session(_model_path(HubFile("rawi_v2.onnx", "TigreGotico/rawi-v2")), None)
    v3 = _session(_model_path(HubFile("rawi_v3.onnx", "TigreGotico/rawi-v3")), None)
    rows = []
    for text in inputs():
        bare, logits, _ = model.logits(text)
        entry = {"text": text, "ids": [int(i) for i in backend._ids(bare)[0]] if bare else []}
        if bare:
            ids = {"input": backend._ids(bare)}
            fp32 = _gated_logits(v3.run(["value"], ids)[0][0], v2.run(["output"], ids)[0][0].argmax(-1) != 0)
            for ref, lg in (("int8", logits), ("fp32", fp32)):
                entry[ref] = {mode: masked_argmax(text, lg, classes, *flags) for mode, flags in MODES.items()}
        else:
            entry["int8"] = entry["fp32"] = {mode: [] for mode in MODES}
        rows.append(entry)
    text = json.dumps({"modes": {m: list(f) for m, f in MODES.items()}, "inputs": rows},
                      ensure_ascii=False, indent=1)
    text = re.sub(r"\[[\d,\s-]*\]", lambda m: re.sub(r"\s+", "", m.group()).replace(",", ", "), text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + "\n", "utf-8")
    chars = sum(len(r["ids"]) for r in rows)
    print(f"inputs {len(rows)}  characters {chars}  wrote {OUT}")


if __name__ == "__main__":
    main()
