# For agents

<!-- agent-hint:
covers: the code layout, the test command, the pitfalls of this repository
source: text2tashkeel/, tests/, benchmarks/
generated: no
verify: pytest -q tests
see: 05-api-reference.md, 14-regression-suite.md
-->

This page is for a person or an agent that changes the code of text2tashkeel.

## Layout

| Path | Content |
| :--- | :--- |
| `text2tashkeel/__init__.py` | `Diacritizer`, `diacritize`, and the public names in `__all__`. |
| `text2tashkeel/_registry.py` | `_MODELS`, one table that gives each of the 11 model names its `arch`, its files and its constraint flag. `_REGISTRY`, `is_cached`, `BUNDLED`, `EXTERNAL`, `UNCONSTRAINED` and the benchmark scripts read this table. Also `DEFAULT_MODEL`, `register_model` and its `arch` values, and the constraint flags. Each model file name occurs in one location only. |
| `text2tashkeel/_hub.py` | The `_Backend` base class, `HubFile` (a file in the wheel or in a Hugging Face repository), and the onnxruntime session (`Runtime`: providers and `Diacritizer(threads=)`, else `TT_ORT_THREADS`). |
| `text2tashkeel/_rawi.py` | The rawi backends: single head, two heads, and the stitched graph of `rawi-ensemble` and `rawi-fasih`. |
| `text2tashkeel/_baselines.py` | The backends of `bilstm`, `libtashkeel`, `shakkala-int8`, `catt-int8` and `catt-ed-int8`. |
| `text2tashkeel/errors.py` | `Text2TashkeelError`, `ModelDownloadError`, `ModelLoadError`. `_registry._load` turns each download or load failure into one of them. |
| `text2tashkeel/_external.py` | The GPL-3.0 downloads from GitHub (`rawi-fasih`, `barq`) at a pinned commit, with a sha256 check. `BarqBackend.files()` gives the files of `barq`, because the platform and two environment paths select them. |
| `text2tashkeel/orthography.py` | The constraint decoder: which classes a letter can take. |
| `text2tashkeel/waqf.py` | `pausal`. |
| `tools/build_ensemble_v2v3_onnx.py` | Builds the stitched `rawi_ensemble.int8.onnx` from the two int8 members (`--int8 -o`), and checks on `ours-test-sample` that the argmax of `gated_logits` is `gated_cls` (`--reference` compares with an older file). `--sidecar` writes `rawi_ensemble.int8.contract.json`. Needs `onnx`, which no extra installs. |
| `tools/build_logits_golden.py` | Writes `tests/data/logits_golden.json`, the argmax of each mask mode on 200 inputs. Run it after a change to the stitched file or to `orthography.py`. `tools/loom/parity.py` reads it. |
| `benchmarks/suite.py`, `benchmarks/sets.py` | The scorer and the listed regression sets. |
| `benchmarks/results/` | The committed result files that the docs tables read. |
| `benchmarks/scoreboard.py` | Reads the result files and draws the docs figures. |

## Tests

```bash
pip install -e ".[test]"
pytest -q tests
```

`tests/test_docs.py` runs the `# 'value'` examples of the docs and compares each table after a `<!-- results: ... -->` marker with `benchmarks/results/`: a `suite.py table` marker with the output of that command. After a change to a result file, run `python benchmarks/scoreboard.py` and commit the figures.

## Pitfalls

- Give one sentence to each call. The models do not support padded batches; [Inference pipeline](04-inference-pipeline.md#43-batching-read-this-before-you-try-to-speed-it-up) tells why.
- Two caches hold the model files: the Hugging Face cache (`HF_HOME`) for the `hf` names, and `~/.cache/text2tashkeel/` for `rawi-fasih` and `barq`. A file in your own cache hides a download failure that a clean CI runner sees. A test run with a private or empty `HF_HOME` downloads each `hf` model again, and fails with no network.
- `bilstm` is not in the wheel. It needs the `hf` extra.
- No WikiNews or Tanzil sentence text goes into the repository, the docs, an issue or a pull request: give scores and counts only. Their licences do not permit a copy here. The scorer downloads these sets at a pinned address.
- A model in `UNCONSTRAINED` can change a letter. A constraint flag on it raises `ValueError`.
- Each set in `benchmarks/sets.py` is a regression set. Give its `in_rawi_training` note with each score.

---

[← Score a model on a regression set](14-regression-suite.md) · [Home](index.md)
