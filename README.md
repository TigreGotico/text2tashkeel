# text2tashkeel

<!-- agent-hint:
covers: what the package does, install, one example
source: text2tashkeel/__init__.py
generated: no
verify: pytest -q tests/test_docs.py
see: docs/index.md, docs/agents.md
-->

text2tashkeel adds the missing vowel marks (tashkeel) to Arabic text. It has one Python API over eleven diacritization models that run on `onnxruntime`. The default model is in the wheel and works offline.

## Install

```bash
pip install --pre text2tashkeel
```

## Example

```python
from text2tashkeel import Diacritizer
Diacritizer().diacritize("بسم الله الرحمن الرحيم")   # 'بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ'
```

## Documentation

[`docs/index.md`](docs/index.md) links each page: the models and their scores, the API, the CLI and the credits.

