"""Measure the file size and the first-call time of each model on a cold cache.

    python benchmarks/cold_start.py --cache <empty dir> [--runs 3]

The script fills a private cache in *--cache* once (the downloads are not
timed). Then for each model it starts *--runs* fresh `python -I` processes with
no network. Each process times `import text2tashkeel`, the first
`Diacritizer(name).diacritize(sentence)` (build and first inference) and a
second call. The result goes to `results/cold_start.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "cold_start.json"
SENTENCE = "ذهب الولد الى المدرسة"

# The weight files that each model loads: names for `_hub._model_path`, or ("external", name).
FILES = {
    "rawi-ensemble": ["rawi_ensemble.int8.onnx", "rawi_v2.vocab.json"],
    "rawi-v2": ["rawi_v2.onnx", "rawi_v2.vocab.json"],
    "rawi-v2-int8": ["rawi_v2.int8.onnx", "rawi_v2.vocab.json"],
    "rawi-v3-int8": ["rawi_v3.int8.onnx", "rawi_v2.vocab.json"],
    "bilstm": ["bilstm.onnx"],
    "libtashkeel": ["libtashkeel.onnx", "libtashkeel.maps.json"],
    "shakkala-int8": ["shakkala.int8.onnx", "shakkala.in_vocab.json", "shakkala.out_vocab.json"],
    "catt-int8": ["catt.int8.onnx"],
    "catt-ed-int8": ["catt_ed_encoder.int8.onnx", "catt_ed_decoder.int8.onnx"],
    "rawi-fasih": [("external", "rawi_fasih.onnx"), "rawi_v2.vocab.json"],
    "barq": [("external", "libbarq.so"), ("external", "barq.tash")],
}

CHILD = """
import json, sys, time
t0 = time.perf_counter()
import text2tashkeel
t1 = time.perf_counter()
d = text2tashkeel.Diacritizer(sys.argv[1])
d.diacritize(sys.argv[2])
t2 = time.perf_counter()
d.diacritize(sys.argv[2])
t3 = time.perf_counter()
print(json.dumps({"import_s": t1 - t0, "first_call_s": t2 - t1, "second_call_s": t3 - t2}))
"""


def env(cache: Path, offline: bool) -> dict:
    e = dict(os.environ, PYTHONPATH=str(ROOT), HF_HOME=str(cache / "hf"), XDG_CACHE_HOME=str(cache / "xdg"))
    if offline:
        e["HF_HUB_OFFLINE"] = "1"
    return e


def child(code: str, args: list[str], e: dict) -> str:
    out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + code,
                          *args], env=e, capture_output=True, text=True, check=True)
    return out.stdout


def file_bytes(name: str, e: dict) -> list[dict]:
    code = ("import json, os, sys\nfrom text2tashkeel import _hub, _external\nout = []\n"
            "for spec in json.loads(sys.argv[1]):\n"
            "    path = _external.fetch(spec[1]) if isinstance(spec, list) else _hub._model_path(spec)\n"
            "    where = 'repo' if path.startswith(str(_hub._MODELS_DIR)) else "
            "('external cache' if isinstance(spec, list) else 'hf cache')\n"
            "    out.append({'file': os.path.basename(path), 'bytes': os.path.getsize(path), 'from': where})\n"
            "print(json.dumps(out))\n")
    return json.loads(child(code, [json.dumps(FILES[name])], e))


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    import onnxruntime
    sys.path.insert(0, str(ROOT))
    from text2tashkeel import BUNDLED, available_models

    names = available_models()
    print(f"models in: {len(names)}")
    rows, skipped = [], {}
    for name in names:
        try:
            child(CHILD, [name, SENTENCE], env(args.cache, offline=False))  # fills the cache, not timed
        except subprocess.CalledProcessError as err:
            skipped[name] = err.stderr.strip().splitlines()[-1]
            print(f"skip {name}: {skipped[name]}")
            continue
        files = file_bytes(name, env(args.cache, offline=True))
        runs = []
        for _ in range(args.runs):
            load = os.getloadavg()[0]
            run = json.loads(child(CHILD, [name, SENTENCE], env(args.cache, offline=True)))
            run["load_1min"] = round(load, 2)
            runs.append(run)
        rows.append({
            "model": name, "bundled": name in BUNDLED, "files": files,
            "bytes": sum(f["bytes"] for f in files),
            **{f"{k}_median": statistics.median(r[k] for r in runs)
               for k in ("import_s", "first_call_s", "second_call_s")},
            "runs": runs,
        })
        print(f"{name}: {rows[-1]['first_call_s_median']:.3f} s, {rows[-1]['bytes']:,} bytes")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({
        "sentence": SENTENCE,
        "machine": {"cpu": cpu_name(), "cores": os.cpu_count(), "python": platform.python_version(),
                    "onnxruntime": onnxruntime.__version__},
        "text2tashkeel_commit": commit,
        "runs_per_model": args.runs,
        "skipped": skipped,
        "models": rows,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"rows out: {len(rows)} (skipped {len(skipped)})")


if __name__ == "__main__":
    main()
