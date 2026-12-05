"""The exceptions of text2tashkeel."""


class Text2TashkeelError(Exception):
    """Base class for all text2tashkeel errors."""


class ModelDownloadError(Text2TashkeelError):
    """A model file is not in the wheel or the cache, and the download failed.

    ``__cause__`` holds the network error, the missing ``hf`` extra, or the
    sha256 mismatch. ``source`` names the file that failed.
    """

    def __init__(self, model_id: str, source: str, cause: Exception) -> None:
        self.model_id = model_id
        self.source = source
        super().__init__(
            f"Could not fetch {source} for model {model_id!r} ({cause}). Check the "
            f"network, or select a model in BUNDLED, which needs no download."
        )


class ModelLoadError(Text2TashkeelError):
    """The model files are present but did not load.

    Covers a corrupt or truncated file (bad ONNX graph, bad JSON) and a native
    library that does not load. ``__cause__`` holds the file error.
    """

    def __init__(self, model_id: str, cause: Exception) -> None:
        self.model_id = model_id
        super().__init__(
            f"Model files for {model_id!r} are present but did not load ({cause}). "
            f"Delete the corrupt file from the cache and retry, or select another model."
        )
