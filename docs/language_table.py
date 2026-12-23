"""Write the language table of docs/08-models-and-benchmarks.md.

    python docs/language_table.py            # write the table
    python docs/language_table.py --check    # exit 1 when the page differs from pyproject.toml or the registry

The supported languages are the ``Natural Language`` classifiers of pyproject.toml.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text2tashkeel import DEFAULT_MODEL, available_models  # noqa: E402

PAGE = ROOT / "docs" / "08-models-and-benchmarks.md"
BLOCK = re.compile(r"(?<=<!-- table: docs/language_table.py -->\n\n)(?:\|.*\n)+")

#: The first rows of the table, in this order: tag -> (name, PyPI ``Natural Language`` classifier).
LEADERS = {
    "pt-PT": ("Portuguese (Portugal)", "Portuguese"), "pt-BR": ("Portuguese (Brazil)", "Portuguese (Brazilian)"),
    "es-CO": ("Spanish (Colombia)", "Spanish"), "fr-FR": ("French", "French"), "it-IT": ("Italian", "Italian"),
    "de-DE": ("German", "German"), "nl-NL": ("Dutch", "Dutch"), "da-DK": ("Danish", "Danish"),
    "kab": ("Kabyle", None), "hi-IN": ("Hindi", "Hindi"), "bn-IN": ("Bengali (India)", "Bengali"),
    "mwr": ("Marwari", None),
}
#: The languages that follow the leaders, in code order.
OTHERS = {"ar": ("Arabic", "Arabic")}


def supported() -> set:
    """The names of the ``Natural Language`` classifiers of pyproject.toml."""
    return set(re.findall(r'"Natural Language :: ([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8")))


def table() -> str:
    names = supported()
    rows = {**LEADERS, **OTHERS}
    unlisted = names - {classifier for _, classifier in rows.values()}
    if unlisted:
        raise SystemExit(f"add these languages to OTHERS: {sorted(unlisted)}")
    lines = ["| Tag | Language | Default model | Other models |", "| :--- | :--- | :--- | :--- |"]
    for tag, (name, classifier) in rows.items():
        if classifier in names:
            others = ", ".join(f"`{m}`" for m in available_models() if m != DEFAULT_MODEL)
            lines.append(f"| `{tag}` | {name} | `{DEFAULT_MODEL}` | {others} |")
        else:
            lines.append(f"| `{tag}` | {name} | not supported |  |")
    return "\n".join(lines) + "\n"


def main() -> int:
    page = PAGE.read_text(encoding="utf-8")
    fresh, blocks = BLOCK.subn(lambda _: table(), page)
    if blocks != 1:
        raise SystemExit(f"{PAGE.name}: {blocks} table blocks, expected 1")
    if sys.argv[1:] == ["--check"]:
        if fresh != page:
            print(f"{PAGE.name} is out of date: run python docs/language_table.py")
        return int(fresh != page)
    PAGE.write_text(fresh, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
