"""Model files and onnxruntime sessions."""

from __future__ import annotations

import os
from pathlib import Path

import onnxruntime as ort

_MODELS_DIR = Path(__file__).parent / "models"

# The wheel ships the INT8 models, the stitched flagship and every vocab JSON.
# Local file name -> (Hugging Face repo, remote file name) of the files fetched
# on first use with the `hf` extra.
_HF_SOURCES = {
    "rawi.onnx":          ("TigreGotico/rawi",                   "diacritization_model_lstm.onnx"),
    "rawi_v2.onnx":       ("TigreGotico/rawi-v2",                "rawi_v2.onnx"),
    "rawi_v3.onnx":       ("TigreGotico/rawi-v3",                "rawi_v3.onnx"),
    "rawi_ensemble.onnx": ("TigreGotico/rawi-ensemble",         "rawi_ensemble.onnx"),
    "bilstm.onnx":        ("TigreGotico/bilstm-diacritizer",     "bilstm.onnx"),
    "libtashkeel.onnx":   ("TigreGotico/libtashkeel-diacritizer", "libtashkeel.onnx"),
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
    """The bundled file, else the file downloaded from its Hugging Face repo."""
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
