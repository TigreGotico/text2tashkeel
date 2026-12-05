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


class _DownloadFailed(Exception):
    """A file did not download. ``_registry`` adds the model name and raises ModelDownloadError."""

    def __init__(self, source: str, cause: Exception) -> None:
        super().__init__(source)
        self.source = source
        self.cause = cause


def _cached_path(filename: str) -> str | None:
    """The bundled file, else the file in the Hugging Face cache, else None. Makes no request."""
    local = _MODELS_DIR / filename
    if local.exists():
        return str(local)
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    cached = try_to_load_from_cache(*_HF_SOURCES[filename])
    return cached if isinstance(cached, str) else None


def _model_path(filename: str) -> str:
    """The bundled file, else the cached file, else the file downloaded from its Hugging Face repo.

    A cached file makes no request. A download that cannot reach the Hub fails
    after one metadata request of ``HF_HUB_ETAG_TIMEOUT`` seconds (default 10):
    ``hf_hub_download`` alone retries an unreachable Hub for minutes.
    """
    cached = _cached_path(filename)
    if cached:
        return cached
    repo, remote = _HF_SOURCES[filename]
    source = f"{remote!r} from https://huggingface.co/{repo}"
    try:
        from huggingface_hub import constants, get_hf_file_metadata, hf_hub_download, hf_hub_url
    except ImportError as e:
        raise _DownloadFailed(
            source, ImportError(f"{filename!r} is not in the wheel; install the extra: "
                                f"pip install text2tashkeel[hf]")
        ) from e
    try:
        get_hf_file_metadata(hf_hub_url(repo, remote), timeout=constants.HF_HUB_ETAG_TIMEOUT)
        return hf_hub_download(repo, remote)
    except Exception as e:
        raise _DownloadFailed(source, e) from e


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
