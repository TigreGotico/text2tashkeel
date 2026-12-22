# 8. Models and benchmarks

<!-- agent-hint:
covers: the supported languages, the 11 registry names, the stitched default rawi-ensemble, the summary scores, known limits
source: pyproject.toml, text2tashkeel/_registry.py, text2tashkeel/_rawi.py, benchmarks/results/, benchmarks/scoreboard.py
generated: the language table, by docs/language_table.py; the tables after a results marker must equal benchmarks/results/ (tests/test_docs.py)
verify: python docs/language_table.py --check && pytest -q tests/test_docs.py
see: 10-benchmark-report.md, 14-regression-suite.md, 05-api-reference.md
-->

text2tashkeel has one API over eleven diacritization models. This page tells which languages the models support, what each model is, how the default model works, and what the scores show.

## Languages

The models support Arabic only. The rawi models target Modern Standard Arabic and Classical Arabic, not the spoken dialects.

<!-- table: docs/language_table.py -->

| Tag | Language | Default model | Other models |
| :--- | :--- | :--- | :--- |
| `pt-PT` | Portuguese (Portugal) | not supported |  |
| `pt-BR` | Portuguese (Brazil) | not supported |  |
| `es-CO` | Spanish (Colombia) | not supported |  |
| `fr-FR` | French | not supported |  |
| `it-IT` | Italian | not supported |  |
| `de-DE` | German | not supported |  |
| `nl-NL` | Dutch | not supported |  |
| `da-DK` | Danish | not supported |  |
| `kab` | Kabyle | not supported |  |
| `hi-IN` | Hindi | not supported |  |
| `bn-IN` | Bengali (India) | not supported |  |
| `mwr` | Marwari | not supported |  |
| `ar` | Arabic | `rawi-ensemble` | `rawi-v2`, `rawi-v2-int8`, `rawi-v3-int8`, `bilstm`, `libtashkeel`, `shakkala-int8`, `catt-int8`, `catt-ed-int8`, `rawi-fasih`, `barq` |

`docs/language_table.py` writes this table from the `Natural Language` classifiers of `pyproject.toml` and from `available_models()`.

`Diacritizer` has no language argument, and text in a language that is not supported raises no error. Send only Arabic text to a model. The default model keeps each letter of the other language, but it can write an Arabic mark on one ([known limits](#85-known-limits)):

```python
from text2tashkeel import Diacritizer
Diacritizer().diacritize("Olá, mundo!")   # 'Olá, mundo!'
```

## 8.1 The models

| Name | Architecture | In the wheel | Constraint decoder | Origin |
| :--- | :--- | :--- | :--- | :--- |
| `rawi-ensemble` | rawi-v2 network decides where, rawi-v3 value head decides which; one INT8 ONNX graph | yes | yes | TigreGotico, [`TigreGotico/rawi-ensemble`](https://huggingface.co/TigreGotico/rawi-ensemble) |
| `rawi-v2` | BiLSTM, 75 classes over NFD | no (Hugging Face, `hf` extra) | yes | TigreGotico, [`TigreGotico/rawi-v2`](https://huggingface.co/TigreGotico/rawi-v2) |
| `rawi-v2-int8` | `rawi-v2`, INT8 | yes | yes | quantized from `rawi-v2` |
| `rawi-v3-int8` | BiLSTM with a presence head (where) and a value head (which), INT8 | yes | yes | quantized from [`TigreGotico/rawi-v3`](https://huggingface.co/TigreGotico/rawi-v3) |
| `bilstm` | BiLSTM with Bahdanau attention | no (Hugging Face, `hf` extra) | no | Zain Mahmood, MIT |
| `libtashkeel` | character and hint encoder | no (Hugging Face, `hf` extra) | no | Musharraf Omer, MIT |
| `shakkala-int8` | Shakkala v3, three BiLSTM layers, INT8 | no (Hugging Face, `hf` extra) | no | Ahmad Barqawi, MIT |
| `catt-int8` | CATT encoder-only character transformer, INT8 | no (Hugging Face, `hf` extra) | no | Abjad AI, Apache-2.0 |
| `catt-ed-int8` | CATT encoder and decoder, INT8 | no (Hugging Face, `hf` extra) | no | Abjad AI, Apache-2.0 |
| `rawi-fasih` | rawi-v3 with more training on modern text, stitched | no (GitHub, no extra) | yes | Riad Assoum, GPL-3.0 |
| `barq` | native library: statistical decoder and a small neural model | no (GitHub, no extra) | no | PlanetBlindTech, GPL-3.0 |

`text2tashkeel.BUNDLED` holds the names in the wheel, `EXTERNAL` the names that download from GitHub, and `UNCONSTRAINED` the names with no constraint decoder. [Credits and license](07-credits-and-license.md) gives each source.

A model with a constraint decoder keeps each letter of the input by default. A model in `UNCONSTRAINED` can change a letter, for example `آ` to `أ`, and a constraint flag on it raises `ValueError`. See the [API reference](05-api-reference.md#diacritizer).

The attention memory of `bilstm` grows with the square of the input length. text2tashkeel runs an input of at most 400 characters in one call. It splits a longer input after white space into parts of at most 300 characters, and runs the model on each part with up to 100 characters of context on each side.

## 8.2 The default: `rawi-ensemble`

A diacritizer makes two decisions for each letter: where a mark goes (mark or no mark), and which mark it is. `rawi-ensemble` gives each decision to a different network:

- The rawi-v2 network decides where. Where it predicts no mark, the letter gets no mark.
- The value head of the rawi-v3 network decides which mark goes on each other letter.

The two networks use one vocabulary, so [`tools/build_ensemble_v2v3_onnx.py`](../tools/build_ensemble_v2v3_onnx.py) joins them into one ONNX graph with one input:

```
input → [ rawi-v2 → argmax ]            ─(≠0 ? mark : 0)─┐
                                                          ├→ gated_cls
input → [ rawi-v3 → value head → argmax ] ───────────────┘
```

Any onnxruntime (web, C++, Rust, mobile) runs the graph with no gate code of its own. The host code changes text to ids and classes to marks, because ONNX has no Unicode normalization. The graph runs two LSTM branches for each sentence, so `rawi-v2-int8` is faster. [Run rawi-ensemble in loom](13-loom-export.md) exports the same graph to a loom GGUF.

`rawi-ensemble` is the default because it works offline from the Apache-2.0 wheel on each platform. `barq` and `rawi-fasih` are GPL-3.0 and are not in the wheel, and `barq` is a native library for two platforms.

## 8.3 Scores

`rawi-ensemble` has a strict DER of 2.60% on `ours-test-sample` (10,257 sentences). That set comes from the rawi training corpus, so the value measures fit to that corpus. The source is [`benchmarks/results/ours-test-sample__rawi-ensemble__1.3.0a1__b082d8f1.json`](../benchmarks/results/ours-test-sample__rawi-ensemble__1.3.0a1__b082d8f1.json).

Each set is a regression set. The column "In rawi training" tells if the rawi training corpus holds the set (`yes`, `partly` or `no`). `rawi-ensemble` has the lowest strict DER only on `ours-test-sample`, its own corpus. On each other set, a model from outside rawi has the lowest strict DER:

<!-- results: suite.py table --metric der -->

| Set | n | In rawi training | `rawi-ensemble` | `rawi-v2-int8` | `bilstm` | `libtashkeel` | `rawi-fasih` | `barq` | Lowest strict DER (der %: case ending in, no-mark letters in) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `catt-gt` | 742 | no | 10.39 | 10.71 | 15.15 | 11.64 | 9.57 | 9.56 | `barq` |
| `wikinews-2024` | 356 | no | 10.54 | 11.20 | 16.50 | 10.94 | 9.39 | 8.91 | `barq` |
| `wikinews-2024-any-reference` | 356 | no | 9.63 | 10.37 | 16.03 | 10.18 | 8.64 | 8.08 | `barq` |
| `quran-simple` | 6,236 | no | 11.08 | 11.58 | 4.71 | 15.10 | 10.55 | 6.01 | `bilstm` |
| `wikinews-2014` | 393 | partly | 5.22 | 5.73 | 11.39 | 2.11 | 3.69 | 3.50 | `libtashkeel` |
| `wikinews-2014-clean` | 274 | no | 5.85 | 6.34 | 12.41 | 2.11 | 4.02 | 3.90 | `libtashkeel` |
| `clartts-test` | 205 | partly | 9.05 | 9.19 | 6.41 | 12.61 | 7.74 | 5.81 | `barq` |
| `clartts-test-clean` | 66 | no | 9.24 | 9.75 | 5.97 | 12.31 | 7.84 | 6.76 | `bilstm` |
| `ours-test-sample` | 10,257 | yes | 2.60 | 2.85 | 6.11 | 8.79 | 2.67 | 3.62 | `rawi-ensemble` |

Each cell: text2tashkeel 1.3.0a1, box `homelab-200`. n is the number of sentences scored.

The values are strict DER in percent. `python benchmarks/suite.py table --metric der` prints this table from `benchmarks/results/`. The [benchmark report](10-benchmark-report.md) also gives the sukun-free DER. `barq` has a lower strict DER than `rawi-ensemble` on each set except `ours-test-sample`.

The table below has one row for each name, on `ours-test-sample`. Six names have a suite run on all 10,257 sentences. The other five names have only the registry measurement on the first 1,000 sentences (`catt-ed-int8`: the first 100), from [`benchmarks/results/registry-ours-test-sample.tsv`](../benchmarks/results/registry-ours-test-sample.tsv). Compare rows with the same "Set" value. MB is the sum of the files that the name loads.

<!-- results: model-rows -->

| Model | Set | Strict DER % | Sukun-free DER % | WER % | MB |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `rawi-ensemble` | all 10,257 | 2.60 | 2.43 | 8.43 | 4.9 |
| `rawi-v2-int8` | all 10,257 | 2.85 | 2.68 | 9.13 | 2.5 |
| `rawi-fasih` | all 10,257 | 2.67 | 2.46 | 8.63 | 9.8 |
| `barq` | all 10,257 | 3.62 | 2.59 | 12.05 | 6.2 |
| `bilstm` | all 10,257 | 6.11 | 3.75 | 19.58 | 17.9 |
| `libtashkeel` | all 10,257 | 8.79 | 6.48 | 27.39 | 4.8 |
| `rawi-v2` | first 1,000 | 2.76 | 2.62 | 9.00 | 9.8 |
| `rawi-v3-int8` | first 1,000 | 3.72 | 2.32 | 12.76 | 2.5 |
| `catt-int8` | first 1,000 | 4.07 | 1.94 | 14.56 | 21.6 |
| `shakkala-int8` | first 1,000 | 9.24 | 6.68 | 24.89 | 10.1 |
| `catt-ed-int8` | first 100 | 4.10 | 2.27 | 14.32 | 27.0 |

![Size and strict DER of the 11 names on ours-test-sample](images/scoreboard_size.png)

[`benchmarks/scoreboard.py`](../benchmarks/scoreboard.py) draws the figure from the result files. [Score a model on a regression set](14-regression-suite.md) defines each metric.

## 8.4 Strict and sukun-free DER

- Strict DER counts each letter whose marks differ from the gold marks.
- Sukun-free DER counts a sukun and no mark as the same. Sets differ in where they write the sukun, so this value compares models across conventions.

A large gap between the two values shows a model that writes the sukun where the set has no mark, or the opposite. `rawi-v3-int8` and `catt-int8` have this gap on `ours-test-sample`.

## 8.5 Known limits

- The rawi models remove Quranic marks, the maddah and a mark at the start of the input ([#56](https://github.com/TigreGotico/text2tashkeel/issues/56)).
- `rawi-fasih` keeps each hamza that the input spells. When no class spells the predicted vowel with that hamza, the letter gets the nearest allowed class, and the vowel can change.
- In text that mixes Arabic with another language, `rawi-ensemble`, `rawi-v2` and `rawi-v2-int8` can write an Arabic mark on a letter that is not Arabic ([#107](https://github.com/TigreGotico/text2tashkeel/issues/107)). `libtashkeel` can write a fatha on a space in text with no Arabic letter ([#108](https://github.com/TigreGotico/text2tashkeel/issues/108)).
- A model in `UNCONSTRAINED` can change the letters of the input in the default call.

---

[← Credits and license](07-credits-and-license.md) · [Home](index.md) · [Benchmark report →](10-benchmark-report.md)
