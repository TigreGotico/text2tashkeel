"""Model files, onnxruntime sessions and the backend base class."""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import onnxruntime as ort

_MODELS_DIR = Path(__file__).parent / "models"

class HubFile(NamedTuple):
    """A model file. The wheel ships it when *repo* is ``None``; else it comes from the
    Hugging Face *repo*, where its name is *remote* (default *name*)."""

    name: str
    repo: str | None = None
    remote: str | None = None

    def path(self) -> str:
        return _model_path(self)

    def cached(self) -> bool:
        return _cached_path(self) is not None


class _Backend:
    """A diacritizer backend. Only the rawi backends expose logits and decode class ids."""

    constrained = False

    def _logits(self, text: str):
        raise NotImplementedError(
            "does not expose per-class logits; use a rawi model (rawi-ensemble, rawi-v2, rawi-v2-int8, rawi-v3-int8)")

    def decode(self, bare: str, pred) -> str:
        raise NotImplementedError("cannot decode class ids")


class _DownloadFailed(Exception):
    """A file did not download. ``_registry`` adds the model name and raises ModelDownloadError."""

    def __init__(self, source: str, cause: Exception) -> None:
        super().__init__(source)
        self.source = source
        self.cause = cause


def _cached_path(file: HubFile) -> str | None:
    """The bundled file, else the file in the Hugging Face cache, else None. Makes no request."""
    local = _MODELS_DIR / file.name
    if local.exists():
        return str(local)
    if file.repo is None:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    cached = try_to_load_from_cache(file.repo, file.remote or file.name)
    return cached if isinstance(cached, str) else None


def _model_path(file: HubFile) -> str:
    """The bundled file, else the cached file, else the file downloaded from its Hugging Face repo.

    A cached file makes no request. A download that cannot reach the Hub fails
    after one metadata request of ``HF_HUB_ETAG_TIMEOUT`` seconds (default 10):
    ``hf_hub_download`` alone retries an unreachable Hub for minutes.
    """
    cached = _cached_path(file)
    if cached:
        return cached
    repo, remote = file.repo, file.remote or file.name
    if repo is None:
        raise _DownloadFailed(file.name, FileNotFoundError(
            f"{file.name!r} ships in the wheel but is missing from the install; reinstall text2tashkeel"))
    source = f"{remote!r} from https://huggingface.co/{repo}"
    try:
        from huggingface_hub import constants, get_hf_file_metadata, hf_hub_download, hf_hub_url
    except ImportError as e:
        raise _DownloadFailed(
            source, ImportError(f"{file.name!r} is not in the wheel; install the extra: "
                                f"pip install text2tashkeel[hf]")
        ) from e
    try:
        get_hf_file_metadata(hf_hub_url(repo, remote), timeout=constants.HF_HUB_ETAG_TIMEOUT)
        return hf_hub_download(repo, remote)
    except Exception as e:
        raise _DownloadFailed(source, e) from e


class Runtime(NamedTuple):
    """What a backend passes to ``_session``: the execution providers and the thread count."""

    providers: list | None = None
    threads: int | None = None


def _session(onnx_path, runtime: Runtime | None):
    """An InferenceSession. *runtime.threads* sets the intra- and inter-op threads, else
    TT_ORT_THREADS when set. One thread also runs the graph sequentially, so the output
    does not depend on the kernel schedule."""
    providers, threads = runtime or Runtime()
    opts = ort.SessionOptions()
    threads = threads or os.environ.get("TT_ORT_THREADS")
    if threads:
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = int(threads)
    if runtime and runtime.threads == 1:
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=providers or ["CPUExecutionProvider"]
    )
