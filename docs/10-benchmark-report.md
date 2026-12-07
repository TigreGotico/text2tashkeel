# 10. Benchmark report

<!-- agent-hint:
covers: strict DER of six models on nine regression sets, the training note of each set, the CATT corpus overlap
source: benchmarks/results/*.json (suite.py run files, text2tashkeel 1.3.0a1), benchmarks/catt_overlap.json
generated: no; the table after the results marker must equal the result files (tests/test_docs.py); the figures come from benchmarks/scoreboard.py and benchmarks/catt_overlap.py
verify: pytest -q tests/test_docs.py; python benchmarks/scoreboard.py
see: 14-regression-suite.md, 08-models-and-benchmarks.md
-->

This page gives the strict DER of six models on nine regression sets. Each value comes from one file in [`benchmarks/results/`](../benchmarks/results/), written by `benchmarks/suite.py run` with text2tashkeel 1.3.0a1. [Score a model on a regression set](14-regression-suite.md) tells how the scorer counts a letter and lists the source and licence of each set.

## 10.1 Strict DER for each set and model

Each set is a regression set. "In rawi training" tells if the rawi training corpus holds the set: `yes`, `partly`, or `no`. A score on a set in the training corpus of a model measures memory, not quality. The rawi training corpus holds `ours-test-sample`. The training data of `barq` is not published.

<!-- results: suite.py table -->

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

| Set | n | In rawi training | `rawi-ensemble` | `rawi-v2-int8` | `bilstm` | `libtashkeel` | `rawi-fasih` | `barq` | Lowest sukun-free DER (der_sukun_free %: case ending in, no-mark letters in) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `catt-gt` | 742 | no | 9.31 | 9.66 | 14.11 | 10.89 | 8.72 | 8.76 | `rawi-fasih` |
| `wikinews-2024` | 356 | no | 9.97 | 10.64 | 15.56 | 10.60 | 8.94 | 8.82 | `barq` |
| `wikinews-2024-any-reference` | 356 | no | 9.06 | 9.81 | 15.11 | 9.84 | 8.19 | 8.00 | `barq` |
| `quran-simple` | 6,236 | no | 7.71 | 8.23 | 2.49 | 12.57 | 7.41 | 3.77 | `bilstm` |
| `wikinews-2014` | 393 | partly | 4.66 | 5.20 | 10.52 | 2.04 | 3.32 | 3.36 | `libtashkeel` |
| `wikinews-2014-clean` | 274 | no | 5.18 | 5.71 | 11.33 | 2.04 | 3.58 | 3.73 | `libtashkeel` |
| `clartts-test` | 205 | partly | 7.28 | 7.45 | 6.08 | 12.39 | 6.50 | 4.91 | `barq` |
| `clartts-test-clean` | 66 | no | 7.14 | 7.65 | 5.92 | 12.17 | 6.53 | 5.50 | `barq` |
| `ours-test-sample` | 10,257 | yes | 2.43 | 2.68 | 3.75 | 6.48 | 2.46 | 2.59 | `rawi-ensemble` |

Each cell: text2tashkeel 1.3.0a1, box `homelab-200`. n is the number of sentences scored.

The values are percent. `python benchmarks/suite.py table` prints these two tables from `benchmarks/results/`. A column header names the scoring variant of its metric: [The metrics](14-regression-suite.md#the-metrics) defines each variant. Each file also holds a 95% bootstrap interval for each metric, the sukun-free DER, the WER, the speed and a confusion count of the marks.

![Strict DER for each regression set and model](images/scoreboard_der.png)

[`benchmarks/scoreboard.py`](../benchmarks/scoreboard.py) draws the figure from the result files.

## 10.2 What the table shows

- `rawi-ensemble` has the lowest strict DER only on `ours-test-sample`, a set from its own training corpus.
- `barq` has a lower strict DER than `rawi-ensemble` on each of the other eight sets. It has the lowest value of the six models on `catt-gt`, both `wikinews-2024` sets and `clartts-test`.
- `libtashkeel` has the lowest value on both `wikinews-2014` sets, and `bilstm` on `clartts-test-clean` and `quran-simple`.
- `rawi-fasih`, a rawi-v3 network with more training on modern text, has a lower value than `rawi-ensemble` on each set except `ours-test-sample`.
- The `clean` subsets remove the sentences that share a 10-word window with the rawi training text. The `rawi-ensemble` values on a set and on its clean subset are near each other, so the overlap does not explain the gap to `barq`.

The sets differ in convention, for example in where they write the sukun and the fatha before the article. A value on one set does not compare with a value on another set.

## 10.3 CATT corpus overlap

The CATT training corpus and the rawi corpus share sentences. [`benchmarks/catt_overlap.py`](../benchmarks/catt_overlap.py) matches the bare (unvowelled) sentences and writes [`benchmarks/catt_overlap.json`](../benchmarks/catt_overlap.json):

| Overlap | Value |
| :--- | ---: |
| test split of the rawi corpus in the CATT training corpus | 5.1% |
| test split of the rawi corpus in the rawi training split | 1.7% |
| CATT test set in the rawi training split | 72.2% |

![Overlap of the CATT and rawi corpora](images/catt_contamination.png)

A shared bare sentence does not give the same marks: the sources mark the same letters with different conventions.

---

[← Models and benchmarks](08-models-and-benchmarks.md) · [Home](index.md) · [What makes rawi different →](11-what-makes-rawi-different.md)
