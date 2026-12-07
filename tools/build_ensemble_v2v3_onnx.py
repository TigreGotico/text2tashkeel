"""Stitch the `rawi-v2 + rawi-v3` gated ensemble into one single-input ONNX, and write its contract.

rawi-v2 (the gate, decides where) and rawi-v3 (the value head, decides which)
share one vocabulary and one NFD normalization, so one id sequence feeds both:

    input        : input        int64   [batch, seq]
    output       : gated_cls    int64   [batch, seq]      0 where argmax(v2) == 0, else argmax(v3.value)
                   gated_logits float32 [batch, seq, 75]  v3.value, with class 0 set to
                                                          v0 + relu(max - v0 + 1) where argmax(v2) == 0

so argmax(gated_logits) == gated_cls. The host code makes the ids and writes the marks.

    python tools/build_ensemble_v2v3_onnx.py --int8 -o text2tashkeel/models/rawi_ensemble.int8.onnx
    python tools/build_ensemble_v2v3_onnx.py --sidecar text2tashkeel/models/rawi_ensemble.int8.onnx

The first command builds the graph and checks it; the second writes the sidecar JSON
(`rawi_ensemble.int8.contract.json`) next to the file. Needs `onnx` (build only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort

from text2tashkeel import allowed_classes, pinned_class
from text2tashkeel._hub import HubFile, _model_path
from text2tashkeel._rawi import GATE_MARGIN
from text2tashkeel.orthography import ALIFS, ORTHOGRAPHIC_MARKS

VOCAB = HubFile("rawi_v2.vocab.json")
# The Hugging Face repositories of the members, and their PyTorch checkpoints.
# The Hugging Face repositories of the members at the revision of the int8 files in the
# wheel, and their PyTorch checkpoints.
MEMBERS = {
    "gate": ("TigreGotico/rawi-v2", "758f8f0d129ae7f38227406afa6152032879edf0", "rawi_v2",
             "diacritization_model_lstm_2.pth"),
    "value": ("TigreGotico/rawi-v3", "b53b4c28a5e432bc041cf2ba4246d78666eb5355", "rawi_v3",
              "diacritization_model_lstm_3.pth"),
}
# The stitched repository and the revision that the sidecar names. The sidecar gives the sha256
# of the file there, so a reader can tell whether it is the file in the wheel.
STITCHED = ("TigreGotico/rawi-ensemble", "de3fca3a2f24cf7315a955ba09f73def025209d8")


def _paths(int8: bool) -> tuple[str, str]:
    """The rawi-v2 gate and the rawi-v3 value model."""
    if int8:
        return _model_path(HubFile("rawi_v2.int8.onnx")), _model_path(HubFile("rawi_v3.int8.onnx"))
    return (_model_path(HubFile("rawi_v2.onnx", "TigreGotico/rawi-v2")),
            _model_path(HubFile("rawi_v3.onnx", "TigreGotico/rawi-v3")))


def build(out_path: str, int8: bool = False) -> None:
    try:
        import onnx
    except ModuleNotFoundError:
        sys.exit("tools/build_ensemble_v2v3_onnx.py needs the onnx package: uv pip install onnx")
    from onnx import TensorProto, compose, helper, numpy_helper

    gate_f, val_f = _paths(int8)
    g = compose.add_prefix(onnx.load(gate_f), prefix="g_")
    v = compose.add_prefix(onnx.load(val_f), prefix="v_")
    merged = compose.merge_models(g, v, io_map=[])     # parallel union (g_input, v_input)
    graph = merged.graph
    n_cls = len(json.loads(Path(_model_path(VOCAB)).read_text("utf-8"))["diac_to_idx"])
    onehot0 = np.zeros(n_cls, np.float32)
    onehot0[0] = 1.0

    del graph.input[:]
    graph.input.append(helper.make_tensor_value_info("input", TensorProto.INT64, ["batch", "seq"]))
    graph.initializer.extend([
        numpy_helper.from_array(np.array(0, np.int64), "zero_i64"),
        numpy_helper.from_array(np.array([0], np.int64), "idx0_i64"),
        numpy_helper.from_array(np.array([2], np.int64), "axis2_i64"),
        numpy_helper.from_array(np.array(GATE_MARGIN, np.float32), "gate_margin"),
        numpy_helper.from_array(onehot0, "onehot0"),
    ])
    # The Identity fan-out precedes the subgraphs that read g_input and v_input.
    graph.node.insert(0, helper.make_node("Identity", ["input"], ["v_input"]))
    graph.node.insert(0, helper.make_node("Identity", ["input"], ["g_input"]))
    graph.node.extend([
        helper.make_node("ArgMax", ["g_output"], ["g_cls"], axis=-1, keepdims=0),
        helper.make_node("ArgMax", ["v_value"], ["v_cls"], axis=-1, keepdims=0),
        helper.make_node("Equal", ["g_cls", "zero_i64"], ["is_bare"]),
        helper.make_node("Where", ["is_bare", "zero_i64", "v_cls"], ["gated_cls"]),
        helper.make_node("ReduceMax", ["v_value"], ["v_max"], axes=[-1], keepdims=1),
        helper.make_node("Gather", ["v_value", "idx0_i64"], ["v_at0"], axis=-1),
        helper.make_node("Sub", ["v_max", "v_at0"], ["v_deficit"]),
        helper.make_node("Add", ["v_deficit", "gate_margin"], ["v_deficit_m"]),
        helper.make_node("Relu", ["v_deficit_m"], ["v_boost"]),
        helper.make_node("Cast", ["is_bare"], ["is_bare_f"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["is_bare_f", "axis2_i64"], ["is_bare_f3"]),
        helper.make_node("Mul", ["v_boost", "is_bare_f3"], ["boost_gated"]),
        helper.make_node("Mul", ["boost_gated", "onehot0"], ["boost_cls"]),
        helper.make_node("Add", ["v_value", "boost_cls"], ["gated_logits"]),
    ])
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("gated_cls", TensorProto.INT64, ["batch", "seq"]))
    graph.output.append(
        helper.make_tensor_value_info("gated_logits", TensorProto.FLOAT, ["batch", "seq", n_cls]))
    onnx.checker.check_model(merged)
    onnx.save(merged, out_path)
    print(f"wrote {out_path} ({Path(out_path).stat().st_size / 1e6:.2f} MB)")


def _session(path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def verify(out_path: str, sentences: list[str], reference: str | None = None, int8: bool = False) -> None:
    """Exit 1 unless, on each sentence, argmax(gated_logits) == gated_cls, gated_cls is the
    rule on the two member files, and gated_cls equals the gated_cls of *reference*."""
    c2i = dict(json.loads(Path(_model_path(VOCAB)).read_text("utf-8"))["char_to_idx"])
    sess = _session(out_path)
    gate_f, val_f = _paths(int8)
    gate, val = _session(gate_f), _session(val_f)
    ref = _session(reference) if reference else None
    bad = chars = 0
    for text in sentences:
        bare = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        if not bare:
            continue
        ids = {"input": np.array([[c2i.get(c, c2i["<UNK>"]) for c in bare]], np.int64)}
        cls, logits = sess.run(["gated_cls", "gated_logits"], ids)
        rule = np.where(gate.run(["output"], ids)[0].argmax(-1) == 0, 0, val.run(["value"], ids)[0].argmax(-1))
        ok = (logits.argmax(-1) == cls).all() and (cls == rule).all()
        if ref is not None:
            ok = ok and (ref.run(["gated_cls"], ids)[0] == cls).all()
        bad += not ok
        chars += len(bare)
    print(f"sentences {len(sentences)}  characters {chars}  sentences that differ {bad}")
    if bad:
        sys.exit(1)


def _code_point_ranges(category: str) -> list[list[int]]:
    """The code points of a general *category* as [first, last] ranges."""
    ranges = []
    for cp in range(sys.maxunicode + 1):
        if unicodedata.category(chr(cp)) == category:
            if ranges and ranges[-1][1] == cp - 1:
                ranges[-1][1] = cp
            else:
                ranges.append([cp, cp])
    return ranges


def _hub_sha256(repo: str, revision: str, name: str) -> str | None:
    """The sha256 of *name* in *repo* at *revision*, from the Hub metadata."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    return next((f.lfs.sha256 for f in info.siblings if f.rfilename == name and f.lfs), None)


def _dumps(obj) -> str:
    """JSON with one line for each list of numbers."""
    text = json.dumps(obj, ensure_ascii=False, indent=1)
    return re.sub(r"\[[\d,\s-]*\]", lambda m: re.sub(r"\s+", "", m.group()).replace(",", ", "), text)


def _cps(marks) -> list[int]:
    return sorted(ord(m) for m in marks)


def contract(onnx_path: str) -> dict:
    """The sidecar of the stitched file at *onnx_path*."""
    v = json.loads(Path(_model_path(VOCAB)).read_text("utf-8"))
    c2i = dict(v["char_to_idx"])
    i2d = {i: s for s, i in v["diac_to_idx"].items()}
    classes = [i2d[i] for i in range(len(i2d))]
    arabic = ["".join(c for c in s if "ؐ" <= c <= "ۿ") for s in classes]
    ortho = sorted(ORTHOGRAPHIC_MARKS)
    subsets = [{m for k, m in enumerate(ortho) if n >> k & 1} for n in range(1 << len(ortho))]
    mark_sets = sorted({tuple(_cps(c)) for c in classes if c}, key=lambda t: (len(t), t))
    sess = _session(onnx_path)
    return {
        "file": Path(onnx_path).name,
        "sha256": hashlib.sha256(Path(onnx_path).read_bytes()).hexdigest(),
        "hub": {
            "stitched": {"repo": STITCHED[0], "revision": STITCHED[1], "file": Path(onnx_path).name,
                         "sha256": _hub_sha256(*STITCHED, Path(onnx_path).name)},
            "members": {role: {"repo": repo, "revision": rev, "onnx": f"{stem}.onnx",
                               "int8_onnx": f"{stem}.int8.onnx", "pytorch_checkpoint": pth}
                        for role, (repo, rev, stem, pth) in MEMBERS.items()},
        },
        "tensors": {
            "inputs": [{"name": i.name, "dtype": i.type, "shape": i.shape} for i in sess.get_inputs()],
            "outputs": [{"name": o.name, "dtype": o.type, "shape": o.shape} for o in sess.get_outputs()],
            "batch": "1; the models do not support padded batches",
            "max_len": None,
            "pad_id": c2i["<PAD>"],
            "gate_margin": float(GATE_MARGIN),
            "gated_logits": "rawi-v3 value logits; where argmax(rawi-v2) == 0, class 0 is "
                            "v0 + relu(max - v0 + gate_margin); the other classes keep their scores",
        },
        "input": {
            "normalization": "NFD",
            "removed_after_nfd": {
                "rule": "remove every code point of general category Mn after NFD, with the "
                        "Unicode tables of the reader",
                "category": "Mn",
                "unicode_version": unicodedata.unidata_version,
                "code_point_ranges": _code_point_ranges("Mn"),
                "code_point_ranges_note": "informative: the Mn code points of unicode_version only",
            },
            "row_per_character": "one row for each code point that is left",
            "unknown_id": c2i["<UNK>"],
            "outside_vocabulary": "the character gets unknown_id; its row is in the output, "
                                  "and it gets a mark only when it is a letter (general category L*)",
            "char_to_id": {c: i for c, i in sorted(c2i.items(), key=lambda kv: kv[1])},
        },
        "classes": [{"id": i, "label": _cps(c), "writes": _cps(a)} for i, (c, a) in enumerate(zip(classes, arabic))],
        "constraints": {
            "context": "the set of Mn code points on the same character after NFD, and whether "
                       "the character is a letter (general category L*); nothing else",
            "order": [
                "a character that is not a letter gets class 0",
                "respect_existing: when the mark set has a mark that is not in orthographic_marks "
                "and pinned has the full mark set, the class is that pinned class",
                "preserve_orthography: else the argmax over the classes in allowed[restoration]"
                "[orthographic subset of the mark set], without the classes that hold shadda "
                "(U+0651) and no orthographic mark when the character is in no_shadda_letters and its "
                "mark set has no orthographic mark; the first maximum wins (lowest id)",
                "on a letter with no orthographic mark and restoration false, before that argmax: each "
                "class with an orthographic mark gives its logit to the class with the same other "
                "marks and none, which takes max(own logit, that class logit)",
                "else the argmax over all classes",
                "with preserve_orthography and respect_existing both off: the argmax over all "
                "classes on each character, letter or not",
                "an empty allowed list gives class 0",
            ],
            "orthographic_marks": _cps(ORTHOGRAPHIC_MARKS),
            "no_shadda_letters": _cps(ALIFS),
            "allowed": {
                str(restore).lower(): [{"marks": _cps(s), "classes": allowed_classes(classes, s, restore)}
                                       for s in subsets]
                for restore in (False, True)
            },
            "pinned": [{"marks": list(t), "class": pinned_class(classes, {chr(c) for c in t})}
                       for t in mark_sets],
            "pinned_otherwise": -1,
        },
    }


def _sentences(n: int) -> list[str]:
    from benchmarks import sets
    return sets.load("ours-test-sample")[1][:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", help="build the stitched graph to this path, then check it")
    ap.add_argument("--int8", action="store_true", help="stitch the int8 members (~5 MB)")
    ap.add_argument("--reference", help="a stitched file whose gated_cls the new file must equal")
    ap.add_argument("--sentences", type=int, default=1000, help="sentences of ours-test-sample to check")
    ap.add_argument("--sidecar", help="write the contract JSON of this stitched file next to it")
    args = ap.parse_args()
    if args.out:
        build(args.out, args.int8)
        verify(args.out, _sentences(args.sentences), args.reference, args.int8)
    if args.sidecar:
        path = Path(args.sidecar)
        out = path.with_name(path.name.removesuffix(".onnx") + ".contract.json")
        out.write_text(_dumps(contract(str(path))) + "\n", "utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
