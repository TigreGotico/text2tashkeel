"""The regression sets of benchmarks/suite.py: where each comes from and how to read it.

No set is in this repository. `load` downloads a set on first use, checks its
sha256 and keeps the file as downloaded in the text2tashkeel cache.
"""
from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from text2tashkeel._external import cache_dir

_CATT = "https://raw.githubusercontent.com/abjadai/catt/8d5330499feb85f6625e6af632141ed2ed6065fd/"
_QCRI = ("https://raw.githubusercontent.com/qcri/advancing-arabic-diacritization/"
         "b677f2e35818fe1cc8c71c06a250416e5e4622d1/WikiNews_Benchmarks/")


def _lines(raw: str) -> list[str]:
    return [line.strip() for line in raw.splitlines() if line.strip() and not line.startswith("#")]


def _first_reference(raw: str) -> list[str]:
    return [" ".join(word.split("/")[0] for word in line.split()) for line in _lines(raw)]


def _tanzil(raw: str) -> list[str]:
    return [line.split("|", 2)[2] for line in _lines(raw)]


@dataclass(frozen=True)
class RegressionSet:
    url: str
    sha256: str                       # of the downloaded bytes
    read: Callable[[str], list[str]]
    sentences: int
    licence: str
    in_rawi_training: str             # "no", "partly" or "yes"
    any_reference: bool = False       # a gold word is `form/form/...`, and each form is correct


SETS = {
    "catt-gt": RegressionSet(
        _CATT + "benchmarking/all_models_CATT_data/CATT_data_gt.txt",
        "a021a4247e8974b5c861a408c042a3531ffd0e9562ca229de41018e1530f53bf",
        _lines, 742, "Apache-2.0", "no"),
    "wikinews-2024": RegressionSet(
        _QCRI + "WikiNews_2024_Multi_Ref.txt.diac",
        "f750fa11ad7c8b775dff7a5054e24b36bf6587881ffa02c2919cf7321be87587",
        _first_reference, 356, "none stated; the articles are from Wikinews, CC BY-SA 4.0", "no"),
    "wikinews-2024-any-reference": RegressionSet(
        _QCRI + "WikiNews_2024_Multi_Ref.txt.diac",
        "f750fa11ad7c8b775dff7a5054e24b36bf6587881ffa02c2919cf7321be87587",
        _lines, 356, "none stated; the articles are from Wikinews, CC BY-SA 4.0", "no", any_reference=True),
    "quran-simple": RegressionSet(
        "https://tanzil.net/pub/download/index.php?quranType=simple&outType=txt-2&agree=true",
        "f3268cfe7a400add8a8024fe23368d66f58cc8baa51773fe94e323625c66344b",
        _tanzil, 6236, "CC BY 3.0, Tanzil Project, tanzil.net; the text must not change", "no"),
    "wikinews-2014": RegressionSet(
        _QCRI + "WikiNews_2014.txt.diac",
        "aa6ac8a6efc2aabef0e41c6616154b531103ad60f0e3d262b698ffb54b14edfa",
        _lines, 393, "none stated; the articles are from Wikinews, CC BY-SA 4.0", "partly"),
}


def load(name: str) -> tuple[RegressionSet, list[str]]:
    """The set *name* and its sentences. Raises ValueError when the download has another sha256."""
    regression_set = SETS[name]
    target = cache_dir() / "sets" / f"{regression_set.sha256[:12]}.txt"
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != regression_set.sha256:
        request = urllib.request.Request(regression_set.url, headers={"User-Agent": "text2tashkeel-benchmark"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        got = hashlib.sha256(data).hexdigest()
        if got != regression_set.sha256:
            raise ValueError(f"{name}: sha256 of the download is {got}, expected {regression_set.sha256}")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{got[:8]}.part")
        partial.write_bytes(data)
        partial.replace(target)
    sentences = regression_set.read(target.read_text("utf-8"))
    if len(sentences) != regression_set.sentences:
        raise ValueError(f"{name}: {len(sentences)} sentences, expected {regression_set.sentences}")
    return regression_set, sentences
