# text2tashkeel documentation

<!-- agent-hint:
covers: what text2tashkeel is, and a link to each docs page
source: text2tashkeel/__init__.py, docs/
generated: no
verify: python -c 'import re, glob; t=open("docs/index.md", encoding="utf-8").read().split("\n-" + "->\n", 1)[1]; bad=set(glob.glob("*.md", root_dir="docs")) - {"index.md"} - set(re.findall(r"\]\(([\w.-]+\.md)", t)); assert not bad, bad' && pytest -q tests/test_docs.py
see: agents.md, 05-api-reference.md
-->

text2tashkeel adds the missing vowel marks (tashkeel) to Arabic text. It has one Python API over eleven diacritization models. The models run on `onnxruntime` with `numpy`; `barq` is a native library. The default model, `rawi-ensemble`, is in the wheel and works offline.

```bash
pip install --pre text2tashkeel
```

```python
from text2tashkeel import Diacritizer
Diacritizer().diacritize("بسم الله الرحمن الرحيم")   # 'بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ'
```

The pages do not need Arabic knowledge. Each Arabic example has a romanization and a translation.

## Pages

| # | Page | Content |
| :--- | :--- | :--- |
| 1 | [Arabic script 101](01-arabic-script-101.md) | The writing system, the vowel marks, and why writers omit them. |
| 2 | [The diacritization problem](02-the-diacritization-problem.md) | Why the task needs the context of the full sentence. |
| 3 | [Architecture](03-architecture.md) | The rawi network, layer by layer: tokenizer, embedding, BiLSTM, classifier. |
| 4 | [Inference pipeline](04-inference-pipeline.md) | The path from a Python string to a vowelled string, the ONNX tensor shapes, and why one sentence goes in each call. |
| 5 | [API reference](05-api-reference.md) | Each public name, the `Diacritizer` flags, `register_model` and the CLI. |
| 6 | [Glossary](06-glossary.md) | The Arabic and machine-learning terms of these pages. |
| 7 | [Credits and license](07-credits-and-license.md) | The source, author and licence of each model. |
| 8 | [Models and benchmarks](08-models-and-benchmarks.md) | The supported languages, the 11 models, how the default `rawi-ensemble` works, the summary scores and the known limits. |
| 10 | [Benchmark report](10-benchmark-report.md) | Strict DER of six models on nine regression sets. |
| 11 | [What makes rawi different](11-what-makes-rawi-different.md) | The 75-class label set that restores the hamza and the dagger alef, and the where and which split. |
| 12 | [Install, models and CLI](12-install-models-cli.md) | Install options, downloads, the third-party models and the command line. |
| 13 | [Run rawi-ensemble in loom](13-loom-export.md) | Export `rawi-ensemble` to a loom GGUF and compare it with the ONNX models. |
| 14 | [Score a model on a regression set](14-regression-suite.md) | The scorer, the listed sets, the metrics and the JSON file. |
| | [For agents](agents.md) | The code layout, the test command and the pitfalls. |

[`examples/`](../examples/README.md) has scripts that you can run.

---

[Home](index.md) · [Arabic script 101 →](01-arabic-script-101.md)
