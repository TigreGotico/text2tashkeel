import re
from pathlib import Path

import text2tashkeel


def test_package_root_exposes_only_public_names():
    extra = {n for n in dir(text2tashkeel) if not n.startswith("_")} - set(text2tashkeel.__all__)
    # `annotations` comes from `from __future__ import annotations`; the rest are submodules.
    assert extra == {"annotations", "errors", "orthography", "version", "waqf"}


def test_diacritizer_has_no_public_backend():
    assert not hasattr(text2tashkeel.Diacritizer, "backend")
    assert not hasattr(text2tashkeel.Diacritizer(), "backend")


def test_all_matches_the_names_documented_in_the_api_reference():
    page = (Path(__file__).resolve().parents[1] / "docs" / "05-api-reference.md").read_text(encoding="utf-8")
    sentence = re.search(r"The public names are the names in `text2tashkeel.__all__`: (.*?)\. A module", page, re.DOTALL)
    listed = re.findall(r"`(\w+)`", sentence[1])
    errors = re.search(r"## Errors\n(.*?)\n## ", page, re.DOTALL)[1]
    listed += re.findall(r"^## `(\w+)\(", page, re.MULTILINE)
    listed += [n for n in re.findall(r"`(\w+)`", errors) if n in text2tashkeel.__all__]
    assert sorted(set(listed)) == sorted(text2tashkeel.__all__)
    orthography = re.search(r"## Orthography constraints\n(.*?)\n```", page, re.DOTALL)[1]
    documented = set(re.findall(r"^- `(\w+)", orthography, re.MULTILINE))
    assert documented == set(text2tashkeel.__all__) & set(text2tashkeel.orthography.__all__)
