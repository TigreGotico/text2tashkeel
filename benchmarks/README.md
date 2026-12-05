# Benchmarks

The scorer, the regression sets and the committed results of text2tashkeel.

| Path | Content |
| :--- | :--- |
| `suite.py` | The scorer: `run` scores one model on one set and writes one JSON file; `compare` compares two files. See [`docs/14-regression-suite.md`](../docs/14-regression-suite.md). |
| `sets.py` | The listed regression sets, with source, pinned address, sha256, licence and the `in_rawi_training` note. |
| `results/*.json` | The `suite.py run` files of six models on nine sets, text2tashkeel 1.3.0a1. Counts and scores only, no sentence text. |
| `results/registry-ours-test-sample.tsv` | Strict DER, sukun-free DER, WER, MB and sentences each second of the five names with no suite run, on the first 1,000 sentences of `ours-test-sample` (`catt-ed-int8`: the first 100). |
| `scoreboard.py` | Reads the result files and draws `docs/images/scoreboard_der.png` and `docs/images/scoreboard_size.png`. |
| `catt_overlap.py`, `catt_overlap.json` | The overlap of the CATT and rawi corpora. |
| `filter_catt_test.py` | Removes from the CATT test the sentences that the rawi training text has. |
| `export_rawi_v2.py`, `export_rawi_v3.py` | Export the rawi checkpoints to ONNX. |
| `data/` | The ClArTTS test text with its notice, and the line numbers of the clean subsets. |

The tables of [`docs/08-models-and-benchmarks.md`](../docs/08-models-and-benchmarks.md) and [`docs/10-benchmark-report.md`](../docs/10-benchmark-report.md) read `results/`; `tests/test_docs.py` checks each value.

## Reproduce one result file

```bash
pip install -e ".[bench]"
python benchmarks/suite.py run --set catt-gt --model rawi-ensemble --out benchmarks/results/
python benchmarks/scoreboard.py
```
