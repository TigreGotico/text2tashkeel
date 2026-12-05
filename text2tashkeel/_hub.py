"""Model files, onnxruntime sessions and the backend base class."""

from __future__ import annotations

import os
from pathlib import Path

import onnxruntime as ort

_MODELS_DIR = Path(__file__).parent / "models"

# Local file name -> (Hugging Face repo, remote file name) of the files that the
# wheel does not ship, fetched on first use with the `hf` extra.
_HF_SOURCES = {
    "rawi_v2.onnx":       ("TigreGotico/rawi-v2",                "rawi_v2.onnx"),
    "bilstm.onnx":        ("TigreGotico/bilstm-diacritizer",     "bilstm.onnx"),
    "libtashkeel.onnx":   ("TigreGotico/libtashkeel-diacritizer", "libtashkeel.onnx"),
    "shakkala.int8.onnx":     ("TigreGotico/shakkala-diacritizer", "shakkala_v3.int8.onnx"),
    "shakkala.in_vocab.json": ("TigreGotico/shakkala-diacritizer", "input_vocab_to_int.json"),
    "shakkala.out_vocab.json":("TigreGotico/shakkala-diacritizer", "output_int_to_vocab.json"),
    "catt.int8.onnx":         ("TigreGotico/catt-diacritizer",     "catt_eo.int8.onnx"),
    "catt_ed_encoder.int8.onnx":   ("TigreGotico/catt-diacritizer", "catt_ed_encoder.int8.onnx"),
    "catt_ed_decoder.int8.onnx":   ("TigreGotico/catt-diacritizer", "catt_ed_decoder.int8.onnx"),
}


class _Backend:
    """A diacritizer backend. Only the single-head rawi backend exposes logits and decodes class ids."""

    constrained = False

    def _logits(self, text: str):
        raise NotImplementedError(
            "does not expose per-class logits; use a single-head rawi model (rawi-v2, rawi-v2-int8)")

    def decode(self, bare: str, pred) -> str:
        raise NotImplementedError("cannot decode class ids")


def _model_path(filename: str) -> str:
    """The bundled file, else the file downloaded from its Hugging Face repo."""
    local = _MODELS_DIR / filename
    if local.exists():
        return str(local)
    repo, remote = _HF_SOURCES[filename]
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise FileNotFoundError(
            f"{filename!r} is not in the wheel. Install the download extra to fetch "
            f"it automatically:\n"
            f"    pip install text2tashkeel[hf]\n"
            f"or download {remote!r} from https://huggingface.co/{repo}"
        ) from None
    return hf_hub_download(repo, remote)


def _session(onnx_path, providers):
    """An InferenceSession with TT_ORT_THREADS intra- and inter-op threads, when set.
    Set it to 1 under your own process pool, to avoid oversubscription."""
    opts = ort.SessionOptions()
    threads = os.environ.get("TT_ORT_THREADS")
    if threads:
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = int(threads)
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=providers or ["CPUExecutionProvider"]
    )
