"""The regression sets of benchmarks/suite.py: where each comes from and how to read it.

`load` downloads a set on first use, checks its sha256 and keeps the file as
downloaded in the text2tashkeel cache. Only a set whose licence permits a copy
is in `data/`, with its notice.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from text2tashkeel._external import cache_dir

DATA = Path(__file__).parent / "data"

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
    url: str                          # an address, or the name of a file in `data/`
    sha256: str                       # of the downloaded bytes
    read: Callable[[str], list[str]]
    sentences: int
    licence: str
    in_rawi_training: str             # "no", "partly" or "yes"
    any_reference: bool = False       # a gold word is `form/form/...`, and each form is correct
    clean_ids: str = ""               # key of data/clean-ids.json: keep only these sentences
    sha256_of_sentences: bool = False  # the file has a part that changes; sha256 is of the sentences

    def digest(self, data: bytes) -> str:
        if self.sha256_of_sentences:
            data = "\n".join(self.read(data.decode("utf-8"))).encode("utf-8")
        return hashlib.sha256(data).hexdigest()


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
        "fa5da3c473949f5f32db356613429d6a75717dee8ff49eb8f91b8b0194cd03ab",
        _tanzil, 6236, "CC BY 3.0, Tanzil Project, tanzil.net; the text must not change", "no",
        sha256_of_sentences=True),   # the notice in the file carries the year of the download
    "wikinews-2014": RegressionSet(
        _QCRI + "WikiNews_2014.txt.diac",
        "aa6ac8a6efc2aabef0e41c6616154b531103ad60f0e3d262b698ffb54b14edfa",
        _lines, 393, "none stated; the articles are from Wikinews, CC BY-SA 4.0", "partly"),
    "wikinews-2014-clean": RegressionSet(
        _QCRI + "WikiNews_2014.txt.diac",
        "aa6ac8a6efc2aabef0e41c6616154b531103ad60f0e3d262b698ffb54b14edfa",
        _lines, 274, "none stated; the articles are from Wikinews, CC BY-SA 4.0", "no", clean_ids="wikinews-2014"),
    "clartts-test": RegressionSet(
        "clartts-test.txt", "bc9c0f56ed2677fc1abbe52e04f4e5cbb3ba83cebdee51c8936aa70b557ca6bb",
        _lines, 205, "CC BY 4.0, MBZUAI, Kulkarni et al. 2023", "partly"),
    "clartts-test-clean": RegressionSet(
        "clartts-test.txt", "bc9c0f56ed2677fc1abbe52e04f4e5cbb3ba83cebdee51c8936aa70b557ca6bb",
        _lines, 66, "CC BY 4.0, MBZUAI, Kulkarni et al. 2023", "no", clean_ids="clartts-test"),
    "ours-test-sample": RegressionSet(
        "https://huggingface.co/datasets/TigreGotico/arabic_diacritized_text/resolve/"
        "6b1dd8fe75c19757f930f73a659deb3e0bcc23d6/benchmarks/test-every80.txt",
        "77f798ffe503da125af1ca2c4f869cc58c8d56c0e1c06208b2d8387d5b6f13c2",
        _lines, 10257, "see the dataset card", "yes"),
}


def load(name: str) -> tuple[RegressionSet, list[str]]:
    """The set *name* and its sentences. Raises ValueError when the download has another sha256."""
    if name not in SETS:
        raise ValueError(f"no set {name!r}; the sets are {', '.join(SETS)}")
    regression_set = SETS[name]
    target = DATA / regression_set.url
    if "://" in regression_set.url:
        target = cache_dir() / "sets" / f"{regression_set.sha256[:12]}.txt"
    if not target.exists() or regression_set.digest(target.read_bytes()) != regression_set.sha256:
        if "://" not in regression_set.url:
            raise ValueError(f"{name}: {target} has another sha256 than {regression_set.sha256}")
        request = urllib.request.Request(regression_set.url, headers={"User-Agent": "text2tashkeel-benchmark"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        got = regression_set.digest(data)
        if got != regression_set.sha256:
            raise ValueError(f"{name}: sha256 of the download is {got}, expected {regression_set.sha256}")
        target.parent.mkdir(parents=True, exist_ok=True)
        # A name of its own for each caller: two first uses at the same time must not share a partial file.
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as partial:
            partial.write(data)
        os.replace(partial.name, target)
    sentences = regression_set.read(target.read_text("utf-8"))
    if regression_set.clean_ids:
        clean = json.loads((DATA / "clean-ids.json").read_text("utf-8"))[regression_set.clean_ids]
        if clean["file_sha256"] != regression_set.sha256 or clean["kept_after_drop"] != len(sentences):
            raise ValueError(f"{name}: data/clean-ids.json is for another file")
        sentences = [sentences[i] for i in clean["clean_ids"]]
    if len(sentences) != regression_set.sentences:
        raise ValueError(f"{name}: {len(sentences)} sentences, expected {regression_set.sentences}")
    return regression_set, sentences
