# Install, models and CLI

<!-- agent-hint:
covers: install options, model downloads, the third-party models, the CLI
source: pyproject.toml, text2tashkeel/_hub.py, text2tashkeel/_external.py, text2tashkeel/__main__.py
generated: no
verify: python -c 'import re, subprocess; from text2tashkeel import BUNDLED, EXTERNAL, available_models; t=open("docs/12-install-models-cli.md", encoding="utf-8").read().split("\n-" + "->\n", 1)[1]; names=lambda s: set(re.findall(r"`([a-z0-9-]+)`", s)); assert names(re.search(r"The wheel holds three models:(.*?)\. ", t, re.S)[1]) == BUNDLED and len(BUNDLED) == 3; assert names(re.search(r"The registry has eleven names:(.*?)compares them", t, re.S)[1]) == set(available_models()) and len(available_models()) == 11; assert names(re.search(r"\(([^()]*?), see\s+\[Third-party models\]", t)[1]) == EXTERNAL; c=t.split("\n## CLI",1)[1]; run=subprocess.run(["bash", "-c", re.search(r"```bash\n(.*?)```", c, re.S)[1]], capture_output=True, text=True).stdout; assert run == re.search(r"```text\n(.*?)```", c, re.S)[1], run' && pytest -q tests/test_docs.py
see: 05-api-reference.md, 07-credits-and-license.md
-->

## Install

```bash
pip install --pre text2tashkeel
```

The `--pre` flag installs the latest alpha. The stable release on PyPI is
older and lacks the orthography constraints and `waqf`.

The wheel holds three models: `rawi-ensemble`, `rawi-v2-int8` and
`rawi-v3-int8`. These work offline, with no download and no torch. The other
models download from Hugging Face on first use when the `hf` extra is
installed:

```bash
pip install --pre text2tashkeel        # the three models in the wheel, offline
pip install --pre "text2tashkeel[hf]"  # also download the Hugging Face models on first use
```

Without `[hf]`, asking for a non-bundled model raises a clear message with its
Hugging Face link. You can also point at your own model, such as one trained
on a different corpus, with `register_model(...)`. See [Models](#models). For
development, run `pip install -e ".[test]"`, then run `pytest`.

## Models

The registry has eleven names: the rawi models (`rawi-ensemble`, `rawi-v2`,
`rawi-v2-int8` and `rawi-v3-int8`), `bilstm` and `libtashkeel`, three
exports of models from other authors (`catt-int8`, `catt-ed-int8` and
`shakkala-int8`, see [CATT and Shakkala](#catt-and-shakkala)), and two
third-party models that download from GitHub (`rawi-fasih` and `barq`, see
[Third-party models](#third-party-models)). [Models and benchmarks](08-models-and-benchmarks.md)
compares them.

```python
from text2tashkeel import available_models, Diacritizer
available_models()                 # all models
available_models(bundled_only=True)  # the models that ship in the wheel (offline)
Diacritizer("rawi-v2-int8").diacritize("بسم الله الرحمن الرحيم")
```

`available_models(bundled_only=True)` lists the models that ship in the
wheel. Everything else downloads from Hugging Face on first use, with `[hf]`
installed. A model in the cache loads offline with no request; `is_cached(name)`
tells if it is there. With no network, a model that is not in the cache raises
`ModelDownloadError` in about 10 s. Each model's weights live in its own repo
([`rawi-v2`](https://huggingface.co/TigreGotico/rawi-v2),
[`rawi-v3`](https://huggingface.co/TigreGotico/rawi-v3) (the network of `rawi-v3-int8`),
[`rawi-ensemble`](https://huggingface.co/TigreGotico/rawi-ensemble),
[`bilstm`](https://huggingface.co/TigreGotico/bilstm-diacritizer),
[`libtashkeel`](https://huggingface.co/TigreGotico/libtashkeel-diacritizer)),
grouped in the [Arabic Diacritizers collection](https://huggingface.co/collections/TigreGotico/arabic-diacritizers-tashkeel-6a247318559bcc49e128aa5f).

If you trained a diacritizer on a different corpus, point at it:

```python
from text2tashkeel import register_model, Diacritizer
register_model("my-rawi", "my_model.onnx", "my_vocab.json", arch="rawi")  # or arch="two-head"
Diacritizer("my-rawi").diacritize("نص عربي")
```

`Diacritizer` is callable (`d("...")`) and lazily builds one onnxruntime
session, which it reuses. Construct it once, then call it many times. For
full credits and licenses for every model, see
[`docs/07-credits-and-license.md`](07-credits-and-license.md).

## Third-party models

Two models come from other projects. The wheel does not contain them. On the
first use, text2tashkeel downloads each file from its GitHub repository at a
pinned commit, checks its sha256, and keeps it in `~/.cache/text2tashkeel/`
(or `$XDG_CACHE_HOME/text2tashkeel/`). The download needs no extra package.
Both projects are GPL-3.0: read
[Credits and license](07-credits-and-license.md) before you redistribute them.

```python
from text2tashkeel import Diacritizer
Diacritizer("rawi-fasih").diacritize("ذهب الولد إلى المدرسة صباحا")
Diacritizer("barq").diacritize("ذهب الولد إلى المدرسة صباحا")
```

- `rawi-fasih` is rawi-v3 with more training on modern Arabic text, made for
  the [Fasih](https://github.com/riadassoum/Fasih) screen-reader voices. It is
  one 9.8 MB ONNX file and runs on onnxruntime as the other rawi models do.
- `barq` is [BARQ](https://github.com/PlanetBlindTech/barq), a native library
  with a statistical decoder and a small neural model in one 5.5 MB model
  file. text2tashkeel loads the prebuilt library that BARQ publishes for
  Linux x86-64 and Windows x86-64. On another platform, build BARQ from its
  source, then set `TEXT2TASHKEEL_BARQ_LIB` to the library and, if you want
  another model file, `TEXT2TASHKEEL_BARQ_MODEL`. The prebuilt Linux library
  needs glibc 2.33 or later (Debian 12, Ubuntu 22.04).
- `barq` returns text, not classes, so `Diacritizer("barq", ...)` raises a
  `ValueError` when you pass `preserve_orthography`, `respect_existing` or
  `allow_restoration`. It replaces marks that the text already has.
  text2tashkeel turns off BARQ's spelling restoration (ه to ة), so the
  letters stay as written.
- `text2tashkeel.EXTERNAL` holds the two names, for code that must not
  download: `[m for m in available_models() if m not in EXTERNAL]`.

[Benchmark report](10-benchmark-report.md) gives the strict DER of both
models on nine regression sets.

### CATT and Shakkala

Three more models from other authors are INT8 ONNX exports that TigreGotico
hosts on Hugging Face. They download on first use, as the fp32 rawi files
do, and the wheel does not contain them.

| Name | Model | Files |
|------|-------|-------|
| `catt-int8` | [CATT](https://github.com/abjadai/catt), encoder only: a character transformer in one ONNX file | about 21.6 MB |
| `catt-ed-int8` | CATT, encoder and decoder: two ONNX files | about 27 MB |
| `shakkala-int8` | [Shakkala](https://github.com/Barqawiz/Shakkala) v3: three BiLSTM layers | about 10.1 MB |

- `catt-ed-int8` runs the decoder one time for each character, so it is much
  slower than `catt-int8`, and its time grows with the square of the length.
  text2tashkeel gives it at most 150 characters in one call.
- `catt-int8` reads at most 1,024 characters in one call. text2tashkeel splits a
  longer input between words into parts of at most 500 characters, so a word
  near the start of a part has less context.
- `shakkala-int8` pads each input to 315 characters. It marks the first 315
  characters of a longer input and returns the remainder with no marks.
- CATT knows the 36 letters of its Buckwalter table. text2tashkeel sends it
  only the runs of those letters, with one space between them, and puts the
  marks back into the input. Each other character (punctuation, digits,
  Persian letters, a ligature, tatweel, a newline) stays in its place with
  no mark, and it ends a word for the model. An alef wasla goes to the
  model as a plain alef and stays an alef wasla in the output.
- These models return one mark for each letter with no constraint decoder, so
  `preserve_orthography`, `respect_existing` and `allow_restoration` raise a
  `ValueError`.

## First-call time and size

[`benchmarks/cold_start.py`](../benchmarks/cold_start.py) measures each model in a fresh Python process with no network, after one run that fills the cache. Each value is the median of 3 processes. "First call" is `Diacritizer(name).diacritize(sentence)` on one short sentence: it loads the model files and diacritizes the sentence. "Second call" diacritizes the same sentence again. "Load" is the 1-minute load average of the machine. MB is the sum of the files that the model loads. The result file is [`benchmarks/results/cold_start.json`](../benchmarks/results/cold_start.json).

The machine is a laptop with an 11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz (16 threads), Python 3.14.6 and onnxruntime 1.32.0.

<!-- results: cold-start -->

| Model | In the wheel | MB | Import (ms) | First call (ms) | Second call (ms) | Load |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rawi-ensemble` | yes | 4.9 | 140 | 18 | 1.0 | 3.2 |
| `rawi-v2` | no | 9.8 | 136 | 22 | 0.8 | 3.2 |
| `rawi-v2-int8` | yes | 2.5 | 157 | 12 | 0.9 | 3.2 |
| `rawi-v3-int8` | yes | 2.5 | 136 | 11 | 0.5 | 3.2 |
| `bilstm` | no | 17.9 | 141 | 38 | 1.5 | 3.2 |
| `libtashkeel` | no | 4.8 | 145 | 70 | 1.7 | 3.2 |
| `shakkala-int8` | no | 10.1 | 160 | 470 | 308.7 | 4.2 |
| `catt-int8` | no | 21.6 | 159 | 166 | 2.1 | 4.2 |
| `catt-ed-int8` | no | 27.0 | 150 | 194 | 73.6 | 4.0 |
| `rawi-fasih` | no | 9.8 | 155 | 30 | 0.9 | 4.0 |
| `barq` | no | 6.2 | 196 | 63 | 0.1 | 3.6 |

The times change with the machine and its load. The measurement ran in a source checkout, where `rawi-v2`, `bilstm` and `libtashkeel` load from the repository. A wheel installation downloads these files from Hugging Face, with the same sizes. The operating system can keep the files in its page cache, so the first call reads them from memory.

![First-call time against the size of the model files](images/cold_start.png)

## CLI

```bash
text2tashkeel "الحمد لله رب العالمين"          # default model
echo "محمد رسول الله" | text2tashkeel
```

```text
الحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
مُحَمَّدٌ رَسُولُ اللَّهِ
```

The command reads a file from standard input, one line at a time:

```bash
text2tashkeel -m rawi-v2-int8 < input.txt > output.txt
```


---

[← What makes rawi different](11-what-makes-rawi-different.md) · [Home](index.md) · [Run rawi-ensemble in loom →](13-loom-export.md)
