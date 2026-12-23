"""The logits contract of docs/05-api-reference.md: the masked argmax of ``logits()`` decodes to ``diacritize()``."""
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from text2tashkeel import (
    ORTHOGRAPHIC_MARKS, Diacritizer, allowed_classes, is_cached, pinned_class, source_marks,
)
from text2tashkeel.orthography import ALIFS, VOCALIC_MARKS, hamza_folds

ROOT = Path(__file__).parents[1]
MODELS = ROOT / "text2tashkeel/models"
GOLDEN = json.loads((ROOT / "tests/data/logits_golden.json").read_text("utf-8"))


def masked_argmax(text, logits, classes, preserve=True, respect=True, restore=False):
    """Default flags: a non-letter gets 0, a written vocalic mark set its pinned class, else
    the best class that allowed_classes keeps (the lowest id on a tie)."""
    if not (preserve or respect):
        return [int(i) for i in logits.argmax(-1)]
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
            if not restore and not here & ORTHOGRAPHIC_MARKS:
                row = row.copy()
                for h, q in folds:
                    row[q] = max(row[q], row[h])
            out.append(max(allowed, key=lambda j: (row[j], -j)) if allowed else 0)
        else:
            out.append(int(row.argmax()))
    return out


def _strip(text, keep):
    return " ".join(w if keep(i) else "".join(c for c in unicodedata.normalize("NFD", w) if c not in VOCALIC_MARKS)
                    for i, w in enumerate(text.split(" ")))


def _inputs():
    """1,025 inputs: each ClArTTS test sentence bare, with every second or third word marked, and as written."""
    lines = (ROOT / "benchmarks/data/clartts-test.txt").read_text("utf-8").splitlines()
    variants = (lambda i: False, lambda i: i % 2 == 0, lambda i: i % 2 == 1, lambda i: i % 3 == 0, lambda i: True)
    return [_strip(line, keep) for keep in variants for line in lines]


INPUTS = _inputs()


def test_the_contract_set_has_1025_inputs():
    assert len(INPUTS) == 1025


def _mismatches(model):
    d = Diacritizer(model)
    bad = 0
    for text in INPUTS:
        bare, logits, classes = d.logits(text)
        assert bare == "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        assert classes[0] == ""
        bad += d.decode(bare, masked_argmax(text, logits, classes)) != d.diacritize(text)
    return bad


@pytest.mark.parametrize("model", ["rawi-ensemble", "rawi-v3-int8", "rawi-v2-int8"])
def test_the_masked_argmax_of_the_logits_decodes_to_diacritize(model):
    assert _mismatches(model) == 0


def test_rawi_ensemble_decodes_to_the_golden_classes():
    checked = 0
    for mode, (preserve, respect, restore) in GOLDEN["modes"].items():
        backend = Diacritizer("rawi-ensemble", preserve_orthography=preserve, respect_existing=respect,
                              allow_restoration=restore)._load()
        for row in GOLDEN["inputs"]:
            _, got = backend._predict(unicodedata.normalize("NFD", row["text"]))
            kept = [(int(g), w) for g, w in zip(got if got is not None else [], row["int8"][mode]) if w != -1]
            assert [g for g, _ in kept] == [w for _, w in kept], (row["text"], mode)
            checked += len(kept)
    assert checked == 27780


@pytest.mark.parametrize("model", ["rawi-ensemble", "rawi-v3-int8"])
def test_the_alif_of_anna_takes_no_shadda(model):
    word = unicodedata.normalize("NFD", Diacritizer(model).diacritize("اني اعلم ان الله").split()[2])
    assert word[0] == "ا"
    assert "\u0651" not in word[1:word.index("ن")]


@pytest.mark.parametrize("text, index, word", [
    ("اكرم محمد ابراهيم", 0, "اَكْرَمَ"),
    ("وكان الا قليلا", 1, "اِلَّا"),
    ("فان الله غفور", 0, "فَاِنَّ"),
    ("رواه البخارى في صحيحه", 1, "البُخَارِىُّ"),
    ("خلق الله ادم الى", 2, "ادَمَ"),
    ("سبعمية دينار", 0, "سَبْعِمِيَةِ"),
    ("لكل امري ما نوى", 1, "امْرِيٍ"),
])
def test_a_letter_keeps_the_vowel_of_its_hamza_or_madda_class(text, index, word):
    assert Diacritizer("rawi-ensemble").diacritize(text).split()[index] == word


def test_a_hamza_alif_keeps_a_shadda():
    """سأّل: the written hamza alif takes the shadda that the model gives."""
    d = Diacritizer("rawi-ensemble")
    bare, logits, classes = d.logits("سأل")
    doubled = pinned_class(classes, {"\u064e", "\u0651", "\u0654"})
    logits = logits.copy()
    logits[1, doubled] = logits.max() + 1
    cls = d._load()._constrained_argmax(unicodedata.normalize("NFD", "سأل"), logits)
    assert int(cls[1]) == doubled
    assert "\u0651" in d.decode(bare, cls)


def test_the_argmax_of_gated_logits_is_gated_cls():
    backend = Diacritizer("rawi-ensemble")._load()
    chars = 0
    for text in INPUTS:
        bare = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        cls, logits = backend.sess.run(["gated_cls", "gated_logits"], {"input": backend._ids(bare)})
        assert (logits[0].argmax(-1) == cls[0]).all()
        chars += len(bare)
    assert chars == 42160


def test_the_gate_lifts_class_0_only():
    d = Diacritizer("rawi-v3-int8")
    backend = d._load()
    bare, logits, _ = d.logits("ذهب الولد إلى المدرسة")
    pres, value = backend.sess.run(["presence", "value"], {"input": backend._ids(bare)})
    closed = 1 / (1 + np.exp(-pres[0])) <= 0.5
    assert closed.any() and (~closed).any()
    assert (logits[:, 1:] == value[0][:, 1:]).all()
    assert (logits[~closed, 0] == value[0][~closed, 0]).all()
    assert (logits[closed].argmax(-1) == 0).all()


def test_empty_text_gives_no_logits():
    for model in ("rawi-ensemble", "rawi-v3-int8"):
        assert Diacritizer(model).logits("")[:2] == ("", None)


@pytest.mark.skipif(not is_cached("rawi-fasih"), reason="rawi-fasih is not in the cache")
def test_rawi_fasih_has_no_logits_output():
    with pytest.raises(NotImplementedError, match="gated_logits"):
        Diacritizer("rawi-fasih").logits("كتب")


@pytest.mark.parametrize("ref", ["int8"])
def test_the_golden_file_holds_the_argmax_of_each_mask_mode(ref):
    d = Diacritizer("rawi-ensemble")
    backend = d._load()
    assert len(GOLDEN["inputs"]) == 201
    checked = total = 0
    for row in GOLDEN["inputs"]:
        bare, logits, classes = d.logits(row["text"])
        assert row["ids"] == ([int(i) for i in backend._ids(bare)[0]] if bare else [])
        for mode, flags in GOLDEN["modes"].items():
            got = masked_argmax(row["text"], logits, classes, *flags) if bare else []
            gold = row[ref][mode]
            assert len(got) == len(gold), (row["text"], mode)
            # -1 marks a near tie (tools/build_logits_golden.py TIE) that int8 kernels may flip.
            kept = [(g, w) for g, w in zip(got, gold) if w != -1]
            assert [g for g, _ in kept] == [w for _, w in kept], (row["text"], mode)
            checked += len(kept)
            total += len(gold)
    print(f"checked {checked} of {total} characters")
    assert checked > 0.95 * total


def test_the_sidecar_states_the_file_in_the_wheel():
    side = json.loads((MODELS / "rawi_ensemble.int8.contract.json").read_text("utf-8"))
    onnx = MODELS / side["file"]
    assert side["sha256"] == hashlib.sha256(onnx.read_bytes()).hexdigest()
    backend = Diacritizer("rawi-ensemble")._load()
    assert [o["name"] for o in side["tensors"]["outputs"]] == ["gated_cls", "gated_logits"]
    assert [i["name"] for i in side["tensors"]["inputs"]] == ["input"]
    assert side["input"]["unknown_id"] == backend.unk
    assert side["constraints"]["no_shadda_letters"] == sorted(map(ord, ALIFS))
    assert side["input"]["char_to_id"] == backend.c2i
    classes = backend.classes
    assert ["".join(map(chr, c["label"])) for c in side["classes"]] == list(classes)
    assert ["".join(map(chr, c["writes"])) for c in side["classes"]] == [backend.i2a[i] for i in range(len(classes))]
    for restore, rows in side["constraints"]["allowed"].items():
        for row in rows:
            marks = {chr(c) for c in row["marks"]}
            assert row["classes"] == allowed_classes(classes, marks, restore == "true")
    for row in side["constraints"]["pinned"]:
        assert row["class"] == pinned_class(classes, {chr(c) for c in row["marks"]})


def test_the_sidecar_strips_category_mn():
    removed = json.loads((MODELS / "rawi_ensemble.int8.contract.json").read_text("utf-8"))["input"]["removed_after_nfd"]
    assert removed["category"] == "Mn" and "general category Mn" in removed["rule"]
    backend = Diacritizer("rawi-ensemble")._load()
    text = "café كِتَابٌ إِلى آمن"
    bare, _, _ = Diacritizer("rawi-ensemble").logits(text)
    assert bare == "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    ranges = removed["code_point_ranges"]
    model_marks = {ord(c) for label in backend.classes for c in label if "\u0610" <= c <= "\u06ff"}
    assert set(range(0x64B, 0x653)) | {0x670, 0x653, 0x654, 0x655} <= model_marks
    for cp in model_marks:
        assert any(first <= cp <= last for first, last in ranges)
        assert unicodedata.category(chr(cp)) == "Mn"


@pytest.mark.skipif(
    json.loads((MODELS / "rawi_ensemble.int8.contract.json").read_text("utf-8"))["input"]["removed_after_nfd"]
    ["unicode_version"] != unicodedata.unidata_version,
    reason="the ranges are a snapshot of another Unicode version")
def test_the_sidecar_ranges_are_category_mn():
    removed = json.loads((MODELS / "rawi_ensemble.int8.contract.json").read_text("utf-8"))["input"]["removed_after_nfd"]
    listed = {cp for first, last in removed["code_point_ranges"] for cp in range(first, last + 1)}
    assert listed == {cp for cp in range(0x110000) if unicodedata.category(chr(cp)) == "Mn"}
