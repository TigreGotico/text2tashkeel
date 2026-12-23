"""The docs match the code: figure data and the printed values of examples."""
import ast
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md")])
#: `expr  # 'value'`: an example line whose comment is the repr of its result
EXAMPLE = re.compile(r"^(?P<expr>\S.*?)\s+#\s+(?P<want>(['\"\[(]).*?\3|\[.*?\]|\(.*?\)|-?\d+|None|True|False)(\s|$)")


def _example(line):
    """(expr, value) when *line* is an example whose comment is a Python literal, else None."""
    m = EXAMPLE.match(line)
    if not m:
        return None
    try:
        return m["expr"], ast.literal_eval(m["want"])
    except (ValueError, SyntaxError):
        return None


def _example_pages():
    """Pages with example lines; each page's blocks share one namespace, in order."""
    for page in DOCS:
        blocks = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.DOTALL)
        # Blocks before the first import are code sketches, not runnable examples.
        first = next((i for i, b in enumerate(blocks) if "import " in b), len(blocks))
        blocks = [b for b in blocks[first:] if any(_example(line) for line in b.splitlines())]
        if blocks:
            yield page.relative_to(ROOT).as_posix(), blocks


@pytest.mark.parametrize("page, blocks", list(_example_pages()), ids=lambda v: v if isinstance(v, str) else "")
def test_example_prints_its_comment(page, blocks):
    def check(got, want, expr):
        assert got == want, f"{page}: {expr} gives {got!r}, the comment says {want!r}"

    namespace = {"_check": check}
    for block in blocks:
        lines = []
        for line in block.splitlines():
            example = _example(line)
            if example:
                expr, want = example
                line = f"_check({expr}, {want!r}, {expr!r})"
            lines.append(line)
        exec(compile("\n".join(lines), page, "exec"), namespace)  # noqa: S102 - runs the docs examples


sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "docs")]
import language_table  # noqa: E402
import scoreboard  # noqa: E402
import suite  # noqa: E402


def _tables(marker):
    """(page, rows) of each table after `<!-- results: marker -->`; a row is a list of cells."""
    for page in DOCS:
        text = page.read_text(encoding="utf-8")
        for block in re.findall(rf"<!-- results: {marker} -->\n\n((?:\|.*\n)+)", text):
            rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in block.splitlines()]
            yield page.name, rows[0], rows[2:]


def test_set_by_model_tables_are_the_suite_table_output():
    marker = re.compile(r"<!-- results: suite.py table ?(.*?) -->\n\n")
    results = suite.read_results(ROOT / "benchmarks" / "results")
    checked = 0
    for page in DOCS:
        text = page.read_text(encoding="utf-8")
        for m in marker.finditer(text):
            args = suite.parser().parse_args(["table", *m[1].split()])
            want = suite.table(results, args.format, args.metric)
            assert text[m.end():m.end() + len(want)] == want, f"{page.name}: run `suite.py table {m[1]}`"
            checked += 1
    assert checked >= 2


def test_model_rows_come_from_the_result_files():
    rows_by_model = scoreboard.model_rows()
    checked = 0
    for page, header, rows in _tables("model-rows"):
        assert header[1:6] == ["Set", "Strict DER %", "Sukun-free DER %", "WER %", "MB"], page
        for row in rows:
            want = rows_by_model[row[0].strip("`")]
            label = "all 10,257" if want["set"] == "ours-test-sample" else f"first {int(want['sentences']):,}"
            assert row[1] == label, f"{page}: {row[0]} set"
            got = [f"{want[k]:.2f}" for k in ("der_pct", "der_sukun_free_pct", "wer_pct")] + [f"{want['mb']:.1f}"]
            assert row[2:6] == got, f"{page}: {row[0]} {row[2:6]} is not {got}"
            checked += 1
    assert checked >= len(rows_by_model)


def test_default_der_sentence_comes_from_its_file():
    record = scoreboard.runs()["ours-test-sample", "rawi-ensemble"]
    sentence = f"`rawi-ensemble` has a strict DER of {record['der']['value'] * 100:.2f}% on `ours-test-sample`"
    pages = [p.name for p in DOCS if "`rawi-ensemble` has a strict DER of" in p.read_text(encoding="utf-8")]
    assert pages
    for page in DOCS:
        for found in re.findall(r"`rawi-ensemble` has a strict DER of [^%]*% on `[^`]+`", page.read_text(encoding="utf-8")):
            assert found == sentence, f"{page.name}: {found}"


def test_cold_start_table_comes_from_its_file():
    data = scoreboard.cold_start()
    by_model = {row["model"]: row for row in data["models"]}
    checked = 0
    for page, header, rows in _tables("cold-start"):
        assert header == ["Model", "In the wheel", "MB", "Import (ms)", "First call (ms)",
                          "Second call (ms)", "Load"], page
        for row in rows:
            want = by_model[row[0].strip("`")]
            load = statistics.median(run["load_1min"] for run in want["runs"])
            got = ["yes" if want["bundled"] else "no", f"{want['bytes'] / 1e6:.1f}",
                   f"{want['import_s_median'] * 1000:.0f}", f"{want['first_call_s_median'] * 1000:.0f}",
                   f"{want['second_call_s_median'] * 1000:.1f}", f"{load:.1f}"]
            assert row[1:] == got, f"{page}: {row[0]} {row[1:]} is not {got}"
            checked += 1
        text = (ROOT / "docs" / page).read_text(encoding="utf-8")
        machine = data["machine"]
        assert f"{machine['cpu']} ({machine['cores']} threads), Python {machine['python']} " \
               f"and onnxruntime {machine['onnxruntime']}" in text, f"{page}: machine"
        assert f"median of {data['runs_per_model']} processes" in text, f"{page}: runs"
    assert checked == len(by_model)


def test_language_table_is_the_script_output():
    page = language_table.PAGE.read_text(encoding="utf-8")
    assert language_table.BLOCK.findall(page) == [language_table.table()], "run python docs/language_table.py"


def test_language_table_starts_with_the_leaders_and_supports_arabic_only():
    rows = [[c.strip(" `") for c in line.split("|")[1:-1]] for line in language_table.table().splitlines()[2:]]
    assert [r[0] for r in rows] == [*language_table.LEADERS, "ar"]
    assert [r[0] for r in rows if r[2] != "not supported"] == ["ar"]
