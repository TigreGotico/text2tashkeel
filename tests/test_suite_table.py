"""benchmarks/suite.py: the variants map, the argument lists and the `table` output."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import suite  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "suite_results"


def _rates(pred, gold):
    row = np.array([[suite.score(pred, gold)[k] for k in suite.COUNTS]])
    return {m: suite._rate(row, m) for m in suite.RATES}


@pytest.mark.parametrize("metric", list(suite.RATES))
def test_a_wrong_case_ending_counts_only_in_a_case_ending_variant(metric):
    got = _rates("ذَهَبَ الْوَلَدَ", "ذَهَبَ الْوَلَدُ")[metric] > 0
    assert got == suite.VARIANTS[metric]["case_ending"]


@pytest.mark.parametrize("metric", list(suite.RATES))
def test_a_mark_on_a_bare_gold_letter_counts_only_in_a_no_mark_variant(metric):
    # The gold has no mark on any letter; the prediction marks the first letter only.
    got = _rates("كَتب كتب", "كتب كتب")[metric] > 0
    assert got == suite.VARIANTS[metric]["no_mark_class"]


def test_each_rate_and_der_aligned_has_a_variant():
    assert set(suite.VARIANTS) == set(suite.RATES) | {"der_aligned"}
    assert suite.VARIANTS["der_marked"] == {"case_ending": True, "no_mark_class": False,
                                            "sukun_equals_no_mark": False}
    assert suite.VARIANTS["der_sukun_free"]["sukun_equals_no_mark"] is True


def test_run_takes_lists_of_sets_and_models():
    args = suite.parser().parse_args(["run", "--set", "catt-gt", "news=n.txt", "--model", "barq", "bilstm"])
    assert (args.set, args.model, args.limit) == (["catt-gt", "news=n.txt"], ["barq", "bilstm"], None)


def test_run_scores_each_set_with_each_model(monkeypatch):
    calls = []
    monkeypatch.setattr(suite, "run_cell", lambda s, m, out, limit: calls.append((s, m, limit)))
    suite.main(["run", "--set", "a", "b", "--model", "x", "y", "--limit", "5"])
    assert calls == [("a", "x", 5), ("a", "y", 5), ("b", "x", 5), ("b", "y", 5)]


def test_mixed_cells_carry_a_marker_and_a_note():
    out = suite.table(suite.read_results(FIXTURE), "md", ["der"])
    assert out == (
        "| Set | n | In rawi training | `rawi-ensemble` | `barq` | "
        "Lowest strict DER (der %: case ending in, no-mark letters in) |\n"
        "| :--- | ---: | :--- | ---: | ---: | :--- |\n"
        "| `catt-gt` | 742 | no | 10.39 [2] | 9.56 [2] | `barq` |\n"
        "| `quran-simple` | mixed | no | 11.08 [2] (n 6,236) | 6.01 [1] (n 100) | `barq` |\n"
        "\n"
        "The cells differ in version or box. n is the number of sentences scored.\n"
        "\n"
        "- [1] text2tashkeel 1.3.0a1, box `homelab-200`\n"
        "- [2] text2tashkeel 4.0.2a1, box `laptop`\n")


def test_one_version_and_box_gives_one_note(tmp_path):
    for path in FIXTURE.glob("catt-gt__*.json"):
        shutil.copy(path, tmp_path)
    out = suite.table(suite.read_results(tmp_path), "md", ["der_sukun_free"])
    assert "| `catt-gt` | 742 | no | 9.31 | 8.76 | `barq` |" in out
    assert "sukun-free DER (der_sukun_free %: case ending in, no-mark letters in)" in out
    assert out.endswith("Each cell: text2tashkeel 4.0.2a1, box `laptop`. n is the number of sentences scored.\n")
    assert "[1]" not in out


def test_tsv_has_one_line_for_each_cell():
    lines = suite.table(suite.read_results(FIXTURE), "tsv").splitlines()
    assert lines[0].split("\t") == ["set", "model", "n", "in_rawi_training",
                                    "der (der %: case ending in, no-mark letters in)",
                                    "der_sukun_free (der_sukun_free %: case ending in, no-mark letters in)",
                                    "text2tashkeel", "box"]
    assert lines[1:] == ["catt-gt\trawi-ensemble\t742\tno\t10.39\t9.31\t4.0.2a1\tlaptop",
                         "catt-gt\tbarq\t742\tno\t9.56\t8.76\t4.0.2a1\tlaptop",
                         "quran-simple\trawi-ensemble\t6236\tno\t11.08\t7.71\t4.0.2a1\tlaptop",
                         "quran-simple\tbarq\t100\tno\t6.01\t3.77\t1.3.0a1\thomelab-200"]


def test_model_files_come_from_the_registry():
    files = suite.model_files("rawi-v2-int8")
    assert [f["file"] for f in files] == ["rawi_v2.int8.onnx", "rawi_v2.vocab.json"]


def test_model_files_cover_each_registry_name(monkeypatch, tmp_path):
    from text2tashkeel import _external, _hub
    from text2tashkeel._registry import _REGISTRY

    def stub(name):
        path = tmp_path / name
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setattr(_hub, "_model_path", lambda file: stub(file.name))
    monkeypatch.setattr(_external, "fetch", stub)
    for name in _REGISTRY:
        assert suite.model_files(name), name


def test_two_files_for_one_cell_raise(tmp_path):
    src = sorted(FIXTURE.glob("*__*.json"))[0]
    shutil.copy(src, tmp_path / src.name)
    shutil.copy(src, tmp_path / ("x" + src.name))
    with pytest.raises(ValueError, match="two result files"):
        suite.read_results(tmp_path)
