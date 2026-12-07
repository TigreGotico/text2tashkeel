"""Score models on regression sets, compare two scored models, and print the result table.

    python benchmarks/suite.py run --set catt-gt wikinews=wikinews.txt --model rawi-ensemble barq --out results/
    python benchmarks/suite.py compare results/a.json results/b.json
    python benchmarks/suite.py table --results results/ --format md

A set is a text file with one vowelled sentence on each line. `run` writes one
`<set>__<model>__<version>__<model file digest>.json` for each set and model.
docs/14-regression-suite.md gives the metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import socket
import statistics
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

MARKS = {chr(c) for c in range(0x64B, 0x653)}   # tanwin, short vowels, shadda, sukun
SHADDA = "ّ"
SUKUN = "ْ"
DAGGER = "ٰ"
HAMZA_FOLD = str.maketrans("أإآٱؤئ", "ااااوي")
MARK_NAMES = dict(zip(sorted(MARKS), ("fathatan", "dammatan", "kasratan", "fatha", "damma", "kasra",
                                       "shadda", "sukun")))
COUNTS = ("letters", "err", "sukun_free_err", "core_letters", "core_err", "marked", "marked_err",
          "words", "word_err", "word_core_err", "gold_dagger", "pred_dagger", "dagger_hit",
          "letter_changed", "misaligned", "crashed")
# metric → (errors, total)
RATES = {"der": ("err", "letters"), "der_sukun_free": ("sukun_free_err", "letters"),
         "der_no_case_ending": ("core_err", "core_letters"),
         "der_marked": ("marked_err", "marked"),
         "wer": ("word_err", "words"), "wer_no_case_ending": ("word_core_err", "words")}
# metric → its scoring variant (Fadel et al. 2019; Alasmary et al. 2024): "case_ending" is true when
# the last letter of each word counts, "no_mark_class" when a letter whose reference has no mark counts.
VARIANTS = {
    "der": {"case_ending": True, "no_mark_class": True, "sukun_equals_no_mark": False},
    "der_sukun_free": {"case_ending": True, "no_mark_class": True, "sukun_equals_no_mark": True},
    "der_no_case_ending": {"case_ending": False, "no_mark_class": True, "sukun_equals_no_mark": False},
    "der_marked": {"case_ending": True, "no_mark_class": False, "sukun_equals_no_mark": False},
    "der_aligned": {"case_ending": True, "no_mark_class": True, "sukun_equals_no_mark": False},
    "wer": {"case_ending": True, "no_mark_class": True, "sukun_equals_no_mark": False},
    "wer_no_case_ending": {"case_ending": False, "no_mark_class": True, "sukun_equals_no_mark": False},
}
SEED, DRAWS = 0, 1000
#: The sentences that `run` scores when no --limit is given: catt-ed-int8 takes about 1 s for one sentence.
DEFAULT_LIMIT = {"catt-ed-int8": 100}


def strip_marks(text: str) -> str:
    """The model input: *text* in NFC with no combining mark."""
    return "".join(c for c in unicodedata.normalize("NFC", text) if unicodedata.category(c) != "Mn")


def bare_input(gold: str, any_reference: bool) -> str:
    """*gold* with the first form of each `form/form/...` word."""
    return " ".join(w.split("/")[0] for w in gold.split()) if any_reference else gold


def _label(marks: str) -> str:
    return "+".join(MARK_NAMES[m] for m in marks) or "none"


def _is_letter(c: str) -> bool:
    return "؀" <= c <= "ۿ" and unicodedata.category(c) == "Lo"


def _word(word: str) -> list[tuple[str, str, bool]]:
    """(letter, marks, has dagger alef) for each Arabic letter of *word*."""
    out: list[list] = []
    keep = False
    for c in word:
        if c in MARKS:
            if keep:
                out[-1][1] += c
        elif c == DAGGER:
            if keep:
                out[-1][2] = True
        elif unicodedata.category(c) != "Mn":
            keep = _is_letter(c)
            if keep:
                out.append([c, "", False])
    return [(c, (SHADDA if SHADDA in m else "") + "".join(sorted(m.replace(SHADDA, ""))), d)
            for c, m, d in out]


def _words(text: str) -> list[list[tuple[str, str, bool]]]:
    return [w for w in map(_word, unicodedata.normalize("NFC", text).split()) if w]


def score(pred: str | None, gold: str, any_reference: bool = False,
          confusion: dict[str, Counter] | None = None) -> dict[str, int]:
    """Counts for one sentence. *pred* is None when the model raised.

    With *any_reference* a gold word can be `form/form/...`: the totals come from the
    first form, and the errors from the form with the fewest errors.
    *confusion* gets one count for each letter of an aligned sentence: see `MARK_NAMES`.

    A letter is correct when its marks equal the gold marks. The dagger alef and a
    hamza on an alef, waw or ya are not marks here: they have their own counts. When the
    letters of *pred* are not the letters of *gold*, each letter and word is an error.
    """
    n = dict.fromkeys(COUNTS, 0)
    tokens = unicodedata.normalize("NFC", gold).split()
    forms = [[w for w in map(_word, token.split("/") if any_reference else [token]) if w] for token in tokens]
    forms = [f for f in forms if f]
    gold_words = [f[0] for f in forms]
    n["words"] = len(gold_words)
    n["letters"] = sum(map(len, gold_words))
    n["core_letters"] = n["letters"] - n["words"]
    n["marked"] = sum(1 for w in gold_words for _, m, _ in w if m)
    n["gold_dagger"] = sum(1 for w in gold_words for *_, d in w if d)
    pred_words = _words(pred or "")
    n["crashed"] = int(pred is None)

    def letters(words):
        return [[c.translate(HAMZA_FOLD) for c, *_ in w] for w in words]

    if letters(pred_words) != letters(gold_words):
        n["misaligned"] = int(pred is not None)
        n["err"] = n["sukun_free_err"] = n["letters"]
        n["core_err"], n["marked_err"] = n["core_letters"], n["marked"]
        n["word_err"] = n["word_core_err"] = n["words"]
        return n
    for pw, same_word in zip(pred_words, forms):
        same_word = [gw for gw in same_word if len(gw) == len(pw)]
        gw = min(same_word, key=lambda gw: sum(pm != gm for (_, pm, _), (_, gm, _) in zip(pw, gw)))
        wrong = [pm != gm for (_, pm, _), (_, gm, _) in zip(pw, gw)]
        n["err"] += sum(wrong)
        if confusion is not None:
            pairs = [f"{_label(gm)} > {_label(pm)}" for (_, pm, _), (_, gm, _) in zip(pw, gw)]
            confusion["all"].update(pairs)
            if len(gw) > 1 and gw[0][0] == "ا" and gw[1][0] == "ل":
                confusion["alef_before_lam"][pairs[0]] += 1
        n["sukun_free_err"] += sum(pm.replace(SUKUN, "") != gm.replace(SUKUN, "")
                                   for (_, pm, _), (_, gm, _) in zip(pw, gw))
        n["core_err"] += sum(wrong[:-1])
        n["marked_err"] += sum(w for w, (_, gm, _) in zip(wrong, gw) if gm)
        n["word_err"] += any(wrong)
        n["word_core_err"] += any(wrong[:-1])
        n["pred_dagger"] += sum(d for *_, d in pw)
        n["dagger_hit"] += sum(pd and gd for (*_, pd), (*_, gd) in zip(pw, gw))
        n["letter_changed"] += sum(pc != gc for (pc, *_), (gc, *_) in zip(pw, gw))
    return n


def _draws(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, (DRAWS, n))


def _rate(rows: np.ndarray, metric: str, draws: np.ndarray | None = None):
    """The rate of *metric* over all sentences, or one rate per bootstrap draw."""
    err, total = (rows[:, COUNTS.index(k)] for k in RATES[metric])
    if draws is None:
        return float(err.sum() / total.sum()) if total.sum() else 0.0
    return err[draws].sum(1) / np.maximum(total[draws].sum(1), 1)


def summarize(rows: list[list[int]]) -> dict:
    """Totals, and each rate with a 95% interval from a bootstrap over sentences."""
    a = np.array(rows, dtype=np.int64).reshape(-1, len(COUNTS))
    draws = _draws(len(a)) if len(a) else None
    out: dict = {"counts": dict(zip(COUNTS, map(int, a.sum(0))))}
    broken = a[:, COUNTS.index("misaligned")] + a[:, COUNTS.index("crashed")] > 0
    out["der_aligned"] = _rate(a[~broken], "der") if (~broken).any() else None
    for metric in RATES:
        lo, hi = np.percentile(_rate(a, metric, draws), [2.5, 97.5]) if len(a) else (0.0, 0.0)
        out[metric] = {"value": _rate(a, metric), "ci95": [float(lo), float(hi)]}
    return out


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided p for *b* against *c* discordant sentences."""
    if b + c == 0:
        return 1.0
    n, k = b + c, min(b, c)
    log_half = n * math.log(0.5)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
               for i in range(k + 1))
    return min(1.0, 2 * tail)


def compare(a: dict, b: dict) -> dict:
    """Paired difference b − a for each rate, and McNemar on sentences with an error."""
    if a["set"] != b["set"]:
        raise ValueError("the two files score different sets: name, sha256 or number of sentences differ")
    ra, rb = (np.array(x["sentences"], dtype=np.int64).reshape(-1, len(COUNTS)) for x in (a, b))
    if not len(ra):
        raise ValueError("the set has no sentence")
    draws = _draws(len(ra))
    out: dict = {"a": a["model"]["name"], "b": b["model"]["name"], "set": a["set"]["name"]}
    for metric in RATES:
        lo, hi = np.percentile(_rate(rb, metric, draws) - _rate(ra, metric, draws), [2.5, 97.5])
        out[metric] = {"difference": _rate(rb, metric) - _rate(ra, metric), "ci95": [float(lo), float(hi)]}
    ea, eb = (r[:, COUNTS.index("err")] > 0 for r in (ra, rb))
    only_a, only_b = int((ea & ~eb).sum()), int((eb & ~ea).sum())
    out["mcnemar"] = {"only_a_wrong": only_a, "only_b_wrong": only_b, "p": mcnemar(only_a, only_b)}
    return out


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_sets():
    """The module benchmarks/sets.py, also when this file is not the script that runs."""
    name = "text2tashkeel_benchmark_sets"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("sets.py"))
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def _cpu_model() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def model_files(name: str) -> list[dict]:
    """The files of *name* in the registry, downloaded when the cache has no copy."""
    from text2tashkeel import _external, _hub, _registry

    if name == "barq":  # its files depend on the platform and on two environment paths
        paths = [os.environ[v] for v in ("TEXT2TASHKEEL_BARQ_LIB", "TEXT2TASHKEEL_BARQ_MODEL") if os.environ.get(v)]
        paths += [_external.fetch(f) for f in _external.BarqBackend.files() if f]
    else:
        hub_files, external_files = _registry._FILES[name]
        paths = [_hub._model_path(f) for f in hub_files] + [_external.fetch(f) for f in external_files]
    return [{"file": Path(f).name, "bytes": os.path.getsize(f), "sha256": _sha256(f)} for f in paths]


def box() -> str:
    """The label of this machine: `BENCH_BOX`, else the host name."""
    return os.environ.get("BENCH_BOX") or socket.gethostname()


def run(set_name: str, set_path: str | None, model_name: str, limit: int = 0) -> dict:
    """Score *model_name* on the set, with one onnxruntime thread, on Linux on one CPU.

    Without *set_path*, *set_name* is a key of `sets.SETS`.
    """
    import text2tashkeel
    from text2tashkeel import _registry

    if set_path:
        gold = [line.strip() for line in Path(set_path).read_text("utf-8").splitlines() if line.strip()]
        about = {"sha256": _sha256(set_path), "url": Path(set_path).name}
        any_reference = False
    else:
        known, gold = load_sets().load(set_name)
        about = {"sha256": known.sha256, "url": known.url, "licence": known.licence,
                 "in_rawi_training": known.in_rawi_training}
        any_reference = known.any_reference
    gold = gold[:limit] if limit > 0 else gold
    cpus = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if cpus:   # before the model loads, so that its runtime sizes its thread pool for one CPU
        os.sched_setaffinity(0, {min(cpus)})
    rows, ms = [], []
    confusion = {"all": Counter(), "alef_before_lam": Counter()}
    ort_threads = os.environ.get("TT_ORT_THREADS")
    os.environ["TT_ORT_THREADS"] = "1"
    try:
        files = model_files(model_name)
        model = text2tashkeel.Diacritizer(model_name)
        model.diacritize("اختبار")
        threads = len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else None
        for sentence in gold:
            start = time.perf_counter()
            try:
                pred = model.diacritize(strip_marks(bare_input(sentence, any_reference)))
            except Exception:   # noqa: BLE001  a model that raises on a sentence is a result, not a stop
                pred = None
            ms.append((time.perf_counter() - start) * 1000)
            counts = score(pred, sentence, any_reference, confusion)
            rows.append([counts[k] for k in COUNTS])
    finally:
        if cpus:
            os.sched_setaffinity(0, cpus)
        if ort_threads is None:
            del os.environ["TT_ORT_THREADS"]
        else:
            os.environ["TT_ORT_THREADS"] = ort_threads
        _registry._build.cache_clear()   # no one-thread session stays for a later caller
    return {
        "set": {"name": set_name, **about, "sentences": len(gold),
                "sentences_sha256": hashlib.sha256("\n".join(gold).encode("utf-8")).hexdigest()},
        "model": {"name": model_name, "files": files, "bytes": sum(f["bytes"] for f in files)},
        "text2tashkeel": text2tashkeel.__version__,
        "variants": VARIANTS,
        "bootstrap": {"draws": DRAWS, "seed": SEED},
        **summarize(rows),
        "speed": {"box": box(), "cpu": _cpu_model(), "one_cpu": bool(cpus), "onnxruntime_threads": 1, "process_threads": threads, "median_ms": statistics.median(ms) if ms else 0.0,
                  "p90_ms": float(np.percentile(ms, 90)) if ms else 0.0,
                  "letters_per_second": sum(r[0] for r in rows) / (sum(ms) / 1000) if ms else 0.0},
        "confusion": {k: dict(v.most_common()) for k, v in confusion.items()},
        "columns": list(COUNTS),
        "sentences": rows,
    }


TABLE_METRICS = {"der": "strict DER", "der_sukun_free": "sukun-free DER"}


def _variant_label(metric: str) -> str:
    v = VARIANTS[metric]
    return (f"{metric} %: case ending {'in' if v['case_ending'] else 'out'}, "
            f"no-mark letters {'in' if v['no_mark_class'] else 'out'}")


def read_results(directory: str | Path) -> dict:
    """(set, model) → the record of each `run` file in *directory*."""
    out = {}
    for path in sorted(Path(directory).glob("*__*.json")):
        record = json.loads(path.read_text("utf-8"))
        key = record["set"]["name"], record["model"]["name"]
        if key in out:
            raise ValueError(f"two result files for set {key[0]!r} and model {key[1]!r} in {directory}; "
                             f"move one of them: {path.name}")
        out[key] = record
    return out


def _order(names, known) -> list[str]:
    return [n for n in known if n in names] + sorted(set(names) - set(known))


def table(results: dict, fmt: str = "md", metrics=tuple(TABLE_METRICS)) -> str:
    """The set × model table of *metrics* for the records of `read_results`."""
    from text2tashkeel._registry import _REGISTRY

    sets = _order({s for s, _ in results}, load_sets().SETS)
    models = _order({m for _, m in results}, _REGISTRY)

    def cell(record):
        return record["text2tashkeel"], record["speed"]["box"]

    if fmt == "tsv":
        head = ["set", "model", "n", "in_rawi_training", *(f"{m} ({_variant_label(m)})" for m in metrics),
                "text2tashkeel", "box"]
        lines = ["\t".join(head)]
        for s in sets:
            for m in models:
                if (s, m) in results:
                    r = results[s, m]
                    version, where = cell(r)
                    lines.append("\t".join([s, m, str(r["set"]["sentences"]), r["set"].get("in_rawi_training", ""),
                                            *(f"{r[k]['value'] * 100:.2f}" for k in metrics), version, where]))
        return "\n".join(lines) + "\n"
    keys = sorted({cell(r) for r in results.values()}, key=str)
    mark = {k: f" [{i}]" for i, k in enumerate(keys, 1)} if len(keys) > 1 else {k: "" for k in keys}
    blocks = []
    for metric in metrics:
        lines = [f"| Set | n | In rawi training | {' | '.join(f'`{m}`' for m in models)} | "
                 f"Lowest {TABLE_METRICS[metric]} ({_variant_label(metric)}) |",
                 "| :--- | ---: | :--- | " + "---: | " * len(models) + ":--- |"]
        for s in sets:
            row = {m: results[s, m] for m in models if (s, m) in results}
            ns = {r["set"]["sentences"] for r in row.values()}
            n = f"{ns.pop():,}" if len(ns) == 1 else "mixed"
            training = next(iter(row.values()))["set"].get("in_rawi_training", "")
            values = [f"{row[m][metric]['value'] * 100:.2f}{mark[cell(row[m])]}"
                      + (f" (n {row[m]['set']['sentences']:,})" if n == "mixed" else "") if m in row else "–"
                      for m in models]
            lowest = min(row, key=lambda m: row[m][metric]["value"])
            lines.append(f"| `{s}` | {n} | {training} | {' | '.join(values)} | `{lowest}` |")
        blocks.append("\n".join(lines))
    if len(keys) == 1:
        notes = ["Each cell: text2tashkeel {}, box `{}`. n is the number of sentences scored.".format(*keys[0])]
    else:
        notes = ["The cells differ in version or box. n is the number of sentences scored.", ""] + [
            f"- [{i}] text2tashkeel {v}, box `{b}`" for i, (v, b) in enumerate(keys, 1)]
    return "\n\n".join(blocks) + "\n\n" + "\n".join(notes) + "\n"


def run_cell(set_arg: str, model: str, out_dir: str, limit: int | None) -> Path:
    """Score *model* on the set of *set_arg* (`NAME` or `NAME=FILE`) and write its JSON file."""
    name, _, path = set_arg.partition("=")
    limit = DEFAULT_LIMIT.get(model, 0) if limit is None else limit
    result = run(name, path or None, model, limit)
    digest = hashlib.sha256("".join(f["sha256"] for f in result["model"]["files"]).encode()).hexdigest()[:8]
    part = f"__first{limit}" if limit > 0 else ""
    out = Path(out_dir) / f"{name}{part}__{model}__{result['text2tashkeel']}__{digest}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False), "utf-8")
    counts, aligned = result["counts"], result["der_aligned"]
    print(f"{out}: {result['set']['sentences']} sentences, {counts['letters']} letters, "
          + ", ".join(f"{m} {result[m]['value']:.2%}" for m in RATES)
          + (f", der on aligned sentences {aligned:.2%}" if aligned is not None else "")
          + f", misaligned {counts['misaligned']} ({counts['misaligned'] / max(result['set']['sentences'], 1):.2%})"
          f", crashed {counts['crashed']}, median {result['speed']['median_ms']:.1f} ms", flush=True)
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True, nargs="+", metavar="NAME[=FILE]",
                   help="sets of benchmarks/sets.py, or a name and a file with one sentence on each line; "
                        "`all` gives each listed set")
    r.add_argument("--model", required=True, nargs="+", help="model names; `all` gives each registry name")
    r.add_argument("--out", default=".")
    r.add_argument("--limit", type=int, default=None,
                   help=f"score only the first N sentences; 0 scores all (default: 0, {DEFAULT_LIMIT})")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    t = sub.add_parser("table")
    t.add_argument("--results", default=str(Path(__file__).with_name("results")))
    t.add_argument("--format", choices=("md", "tsv"), default="md")
    t.add_argument("--metric", nargs="+", choices=tuple(TABLE_METRICS), default=list(TABLE_METRICS))
    return ap


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.cmd == "compare":
        a, b = (json.loads(Path(p).read_text("utf-8")) for p in (args.a, args.b))
        print(json.dumps(compare(a, b), indent=1, ensure_ascii=False))
    elif args.cmd == "table":
        print(table(read_results(args.results), args.format, args.metric), end="")
    else:
        from text2tashkeel._registry import _REGISTRY

        sets = list(load_sets().SETS) if args.set == ["all"] else args.set
        models = list(_REGISTRY) if args.model == ["all"] else args.model
        for set_arg in sets:
            for model in models:
                run_cell(set_arg, model, args.out, args.limit)


if __name__ == "__main__":
    main()
