import text2tashkeel


def test_package_root_exposes_only_public_names():
    extra = {n for n in dir(text2tashkeel) if not n.startswith("_")} - set(text2tashkeel.__all__)
    # `annotations` comes from `from __future__ import annotations`; the rest are submodules.
    assert extra == {"annotations", "errors", "orthography", "version", "waqf"}


def test_diacritizer_has_no_public_backend():
    assert not hasattr(text2tashkeel.Diacritizer, "backend")
    assert not hasattr(text2tashkeel.Diacritizer(), "backend")
