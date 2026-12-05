# Install, models and CLI

## Install

```bash
pip install --pre text2tashkeel
```

The `--pre` flag installs the latest alpha. The stable release on PyPI is
older and lacks the orthography constraints and `waqf`.

The wheel is small (about 10 MB). It bundles the best models, and these work
fully offline, with no downloads and no torch. The full-precision (fp32)
variants are fetched from Hugging Face on first use, if you opt in:

```bash
pip install --pre text2tashkeel        # int8 + flagship, offline
pip install --pre "text2tashkeel[hf]"  # + auto-download fp32 models on demand
```

Without `[hf]`, asking for a non-bundled model raises a clear message with its
Hugging Face link. You can also point at your own model, such as one trained
on a different corpus, with `register_model(...)`. See [Models](#models). For
development, run `pip install -e ".[test]"`, then run `pytest`.

## Models

Two models cover almost every use. Both ship in the wheel and run offline.

| Use case | Model | DER ↓ | latency | size |
|----------|-------|------:|--------:|-----:|
| **best accuracy (default)** ⭐ | `rawi-ensemble` | **2.03%** | ~2 ms | 4.9 MB |
| **fastest & smallest** | `rawi-v2-int8` | 2.30% | **~1 ms** | **2.5 MB** |

30 model configurations are available for comparison, research, or special
cases: the rawi family (V1/V2/V3 + INT8), two independent diacritizers
(`bilstm` and `libtashkeel`), gated ensembles of them, two baselines from
other authors (`catt` and `shakkala`, see
[CATT and Shakkala](#catt-and-shakkala)), and two third-party
models that download on first use (`rawi-fasih` and `barq`, see
[Third-party models](#third-party-models)).

```python
from text2tashkeel import available_models, Diacritizer
available_models()                 # all models
available_models(bundled_only=True)  # the models that ship in the wheel (offline)
Diacritizer("rawi-v2-int8").diacritize("بسم الله الرحمن الرحيم")
```

`available_models(bundled_only=True)` lists the models that ship in the
wheel. Everything else downloads from Hugging Face on first use, with `[hf]`
installed. Each model's weights live in its own repo
([`rawi`](https://huggingface.co/TigreGotico/rawi),
[`rawi-v2`](https://huggingface.co/TigreGotico/rawi-v2),
[`rawi-v3`](https://huggingface.co/TigreGotico/rawi-v3),
[`rawi-ensemble`](https://huggingface.co/TigreGotico/rawi-ensemble),
[`bilstm`](https://huggingface.co/TigreGotico/bilstm-diacritizer),
[`libtashkeel`](https://huggingface.co/TigreGotico/libtashkeel-diacritizer)),
grouped in the [Arabic Diacritizers collection](https://huggingface.co/collections/TigreGotico/arabic-diacritizers-tashkeel-6a247318559bcc49e128aa5f).

If you trained a diacritizer on a different corpus, point at it:

```python
from text2tashkeel import register_model, Diacritizer
register_model("my-rawi", "my_model.onnx", "my_vocab.json", arch="rawi")  # or arch="rawi-v3"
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

The first 5,000 sentences of the test split (301,588 characters, 62,756
words), from `python benchmarks/benchmark.py --limit 5000 --splits test`
(`benchmarks/results_external_test5000.txt`):

| Model | DER (all) | DER (marked) | WER |
|-------|----------:|-------------:|----:|
| `rawi-ensemble` | 2.02% | 2.94% | 7.41% |
| `rawi-fasih` | 2.08% | 3.12% | 7.68% |
| `barq` | 2.85% | 3.25% | 10.50% |
| `rawi-v3-int8` | 2.99% | 2.92% | 11.59% |

This split comes from the corpus that trained rawi, so it favours the rawi
models. `rawi-fasih` also trained on 150,000 lines of that corpus, and BARQ
does not publish its training data. The Fasih project reports 3.36% DER for
`rawi-fasih` on the WikiNews 2014 news sentences, with no `rawi-ensemble`
value on that set; text2tashkeel has no measurement on such text.

### CATT and Shakkala

Two more models from other authors are ONNX exports that TigreGotico hosts
on Hugging Face. They download on first use, as the fp32 rawi files do, and
the wheel does not contain them.

| Name | Model | Files |
|------|-------|-------|
| `catt`, `catt-int8` | [CATT](https://github.com/abjadai/catt), encoder only: a character transformer in one ONNX file | 78 MB, 21.6 MB |
| `catt-ed`, `catt-ed-int8` | CATT, encoder and decoder: two ONNX files | 93 MB, 27 MB |
| `shakkala`, `shakkala-int8` | [Shakkala](https://github.com/Barqawiz/Shakkala) v3: three BiLSTM layers | 10.2 MB, 10.1 MB |

- `catt-ed` runs the decoder one time for each character, so it is much
  slower than `catt`, and its time grows with the square of the length.
  text2tashkeel gives it at most 150 characters in one call.
- `catt` reads at most 1,024 characters in one call. text2tashkeel splits a
  longer input between words into parts of at most 500 characters, so a word
  near the start of a part has less context.
- `shakkala` pads each input to 315 characters. It marks the first 315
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

## CLI

```bash
text2tashkeel "الحمد لله رب العالمين"          # flagship default
echo "محمد رسول الله" | text2tashkeel
text2tashkeel -m rawi-v2-int8 < input.txt > output.txt
```


---

[← What makes rawi different](11-what-makes-rawi-different.md) · [Home](index.md) · [Run rawi-ensemble in loom →](13-loom-export.md)
