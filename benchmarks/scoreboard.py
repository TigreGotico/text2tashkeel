"""Read the committed result files and draw the docs figures.

    python benchmarks/scoreboard.py          # writes docs/images/scoreboard_*.png and cold_start.png

`results/<set>__<model>__*.json` are `suite.py run` files. `results/cold_start.json` is the `cold_start.py` file. `results/registry-ours-test-sample.tsv`
holds the registry measurement on the first 1,000 sentences of `ours-test-sample`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
IMAGES = Path(__file__).resolve().parents[1] / "docs" / "images"

SETS = ["ours-test-sample", "catt-gt", "wikinews-2024", "wikinews-2024-any-reference",
        "wikinews-2014", "wikinews-2014-clean", "clartts-test", "clartts-test-clean", "quran-simple"]
MODELS = ["rawi-ensemble", "rawi-v2-int8", "rawi-fasih", "barq", "bilstm", "libtashkeel"]


def runs() -> dict:
    """(set, model) -> the JSON record of one suite run."""
    out = {}
    for path in RESULTS.glob("*__*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        out[record["set"]["name"], record["model"]["name"]] = record
    return out


def registry() -> dict:
    """model -> one row of the registry measurement, numbers as float."""
    with open(RESULTS / "registry-ours-test-sample.tsv", encoding="utf-8") as fh:
        return {row["model"]: {k: v if k in ("model", "set") else float(v) for k, v in row.items()}
                for row in csv.DictReader(fh, delimiter="\t")}


def model_rows() -> dict:
    """model -> set, sentences, strict and sukun-free DER %, WER %, MB on ours-test-sample.

    A model with a suite run on all of ours-test-sample takes that run; the
    others take the registry row on the first 1,000 (or 100) sentences.
    """
    data = runs()
    rows = {}
    for model in MODELS:
        record = data["ours-test-sample", model]
        rows[model] = {"set": "ours-test-sample", "sentences": record["set"]["sentences"],
                       "der_pct": record["der"]["value"] * 100,
                       "der_sukun_free_pct": record["der_sukun_free"]["value"] * 100,
                       "wer_pct": record["wer"]["value"] * 100, "mb": record["model"]["bytes"] / 1e6}
    for model, row in registry().items():
        rows[model] = {k: row[k] for k in ("set", "sentences", "der_pct", "der_sukun_free_pct", "wer_pct", "mb")}
    return rows


def cold_start() -> dict:
    """The `cold_start.py` result file."""
    return json.loads((RESULTS / "cold_start.json").read_text(encoding="utf-8"))


# Okabe-Ito: distinct for colour-blind readers, no rainbow.
COLOURS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#CC79A7", "#999999"]

LABEL_OFFSET = {"rawi-fasih": (5, -12), "catt-ed-int8": (-20, 10), "catt-int8": (-50, -14)}
COLD_LABEL_OFFSET = {"rawi-v3-int8": (5, -12), "rawi-fasih": (5, 6), "rawi-v2": (5, -12),
                     "libtashkeel": (-20, 8), "barq": (5, -10)}


def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = runs()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    width = 0.8 / len(MODELS)
    for i, (model, colour) in enumerate(zip(MODELS, COLOURS)):
        values = [data[s, model]["der"]["value"] * 100 for s in SETS]
        ax.bar([x + i * width for x in range(len(SETS))], values, width, label=model, color=colour)
    ax.set_xticks([x + width * (len(MODELS) - 1) / 2 for x in range(len(SETS))])
    ax.set_xticklabels(SETS, rotation=30, ha="right")
    ax.set_ylabel("Strict DER (%), lower is better")
    ax.set_title("Strict DER for each regression set and model")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, ncols=3)
    fig.tight_layout()
    fig.savefig(IMAGES / "scoreboard_der.png", dpi=120)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, row in model_rows().items():
        full = row["set"] == "ours-test-sample"
        ax.scatter(row["mb"], row["der_pct"], color=COLOURS[3] if full else COLOURS[0],
                   marker="s" if full else "o")
        ax.annotate(name, (row["mb"], row["der_pct"]), xytext=LABEL_OFFSET.get(name, (5, 3)),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 30], ["2", "3", "5", "10", "20", "30"])
    ax.minorticks_off()
    ax.set_xlabel("Model files (MB, log scale)")
    ax.set_ylabel("Strict DER (%), lower is better")
    ax.set_title("Size and strict DER on ours-test-sample (in the rawi training data)")
    ax.text(0.01, -0.16, "squares: all 10,257 sentences; circles: first 1,000 sentences "
            "(catt-ed-int8: first 100)", transform=ax.transAxes, fontsize=8, color="#555555")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES / "scoreboard_size.png", dpi=120)


def plot_cold_start() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = cold_start()
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in data["models"]:
        mb, seconds = row["bytes"] / 1e6, row["first_call_s_median"]
        bundled = row["bundled"]
        ax.scatter(mb, seconds, color=COLOURS[0] if bundled else COLOURS[3], marker="o" if bundled else "s")
        ax.annotate(row["model"], (mb, seconds), xytext=COLD_LABEL_OFFSET.get(row["model"], (5, 3)),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 30], ["2", "3", "5", "10", "20", "30"])
    ax.minorticks_off()
    ax.set_xlabel("Model files (MB, log scale)")
    ax.set_ylabel("First call (s): build and first sentence")
    ax.set_title(f"First call in a fresh process, median of {data['runs_per_model']} runs")
    ax.text(0.01, -0.16, f"{data['machine']['cpu']}, {data['machine']['cores']} threads; "
            "circles: in the wheel; squares: other files", transform=ax.transAxes, fontsize=8, color="#555555")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES / "cold_start.png", dpi=120)


if __name__ == "__main__":
    plot()
    plot_cold_start()
