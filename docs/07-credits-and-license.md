# 7. Credits and license

<!-- agent-hint:
covers: the author, source and licence of each model and of the corpus
source: text2tashkeel/_registry.py (_MODELS), text2tashkeel/_hub.py, text2tashkeel/_external.py, LICENSE
generated: no
verify: pytest -q tests/test_docs.py
see: 08-models-and-benchmarks.md, 12-install-models-cli.md
-->

`text2tashkeel` bundles models from three projects. The rawi family is
original research by this project. `bilstm` and `libtashkeel` are
independent third-party models, re-exported here with credit. Please cite
the relevant authors below.

## Original to this project (TigreGotico)

- The rawi models, `rawi-v2` and the two-head rawi-v3 network (`rawi-v3-int8`), by
  TigreGotico: an NFD-based BiLSTM diacritizer that restores the hamza and
  the dagger alef alongside the standard marks, trained on a corpus
  aggregated for this work. Mike Hansen provided training compute for
  V2/V3.
- The where and which split and the default model: using one model to decide
  where a mark goes and another to decide which, and the `rawi-ensemble`
  that fuses rawi-v2 (where) and rawi-v3 (which) into a single ONNX graph
  ([§8.2](08-models-and-benchmarks.md#82-the-default-rawi-ensemble)).
- The analysis: the overlap of the CATT and rawi corpora
  ([§10.3](10-benchmark-report.md#103-catt-corpus-overlap)).
- The toolkit: the unified, dependency-light (numpy plus onnxruntime)
  multi-model API, the INT8 quantizations, the documentation, and the
  benchmark harness.

## The models

### `bilstm`

- Author: Zain Mahmood
- Source: [`Z-Mahmood/arabic-diacritizer-public-release`](https://github.com/Z-Mahmood/arabic-diacritizer-public-release)
- License: MIT
- What is original: the BiLSTM plus Bahdanau-attention architecture, the
  15-class label scheme, the character tokenizer, the trained weights, and
  the DER/WER metric definitions reused in this project's benchmark.
- What this project did: exported the released PyTorch checkpoint to ONNX
  (`bilstm.onnx`), mirrored under MIT at
  [`TigreGotico/bilstm-diacritizer`](https://huggingface.co/TigreGotico/bilstm-diacritizer).
  This project does not ship the upstream sentence cache, so output may
  differ from the upstream demo.

### `rawi-v2` and `rawi-v3-int8`

- Author: TigreGotico
- Source: [`TigreGotico/rawi-v2`](https://huggingface.co/TigreGotico/rawi-v2)
  (model card and training notebook)
- Acknowledgement: TigreGotico built the corpus, the model, and the
  training notebook. Mike Hansen ran the V2/V3 training on his GPUs.
- What is original: a BiLSTM with an NFD-based diacritic scheme (75
  classes, notably restoring hamzas and other marks), the
  trained weights, and the vocabulary.
- What this project did: exported the checkpoints to ONNX and reproduced
  the notebook's exact NFD normalization and letter-only decode in pure
  Python.

### `libtashkeel`

- Author: Musharraf Omer
- Source: [`mush42/libtashkeel`](https://github.com/mush42/libtashkeel)
  (models trained via [`mush42/hareef`](https://github.com/mush42/hareef))
- License: MIT
- What is original: the character-plus-hint encoder model, the 15-target
  scheme with a length input, the vocabulary/hint/target maps, and the
  Rust reference implementation.
- What this project did: exported the project's model to ONNX
  (`libtashkeel.onnx`) with its three JSON maps, mirrored under MIT at
  [`TigreGotico/libtashkeel-diacritizer`](https://huggingface.co/TigreGotico/libtashkeel-diacritizer),
  and ported the pure-prediction path (no hints, no taskeen, no sentence
  segmentation) from the Rust `crates/core/src/lib.rs` to Python.

### `catt-int8` and `catt-ed-int8`

- Author: Abjad AI
- Source: [`abjadai/catt`](https://github.com/abjadai/catt)
- License: Apache-2.0
- What is original: the character transformer, its weights, the tokenizer
  and the 18-tag scheme.
- What this project did: exported the encoder-only model as one ONNX file
  and the encoder-decoder model as two, hosted at
  [`TigreGotico/catt-diacritizer`](https://huggingface.co/TigreGotico/catt-diacritizer),
  and copied the tokenizer into `text2tashkeel/_vendor/catt`. Its file
  `utils.py` carries a BSD notice from the Arabeyes project.

### `shakkala-int8`

- Author: Ahmad Barqawi
- Source: [`Barqawiz/Shakkala`](https://github.com/Barqawiz/Shakkala)
- License: MIT
- What is original: the model, its weights and the two vocabularies.
- What this project did: exported version 3 to ONNX, hosted at
  [`TigreGotico/shakkala-diacritizer`](https://huggingface.co/TigreGotico/shakkala-diacritizer).

### `rawi-fasih`

- Author: Riad Assoum
- Source: [`riadassoum/Fasih`](https://github.com/riadassoum/Fasih),
  `third_party/rawi/rawi_fasih.onnx`, with the training scripts in
  `tools/rawi_ft`
- License: GPL-3.0 (the license of the Fasih repository)
- What is original: the fine-tuning of rawi-v3 on modern Arabic text and
  the export with the class output of the rawi ensemble.
- What this project did: nothing to the file. text2tashkeel downloads it
  from the pinned commit and decodes it with the rawi vocabulary.

### `barq`

- Author: PlanetBlindTech, with assistance from Riad Assoum
- Source: [`PlanetBlindTech/barq`](https://github.com/PlanetBlindTech/barq)
- License: GPL-3.0
- What is original: the library, its model format and the model.
- What this project did: a `ctypes` call into the library's C API.
  text2tashkeel downloads the prebuilt library and the model from the
  pinned commit and contains no BARQ code.

## The benchmark corpus

[`TigreGotico/arabic_diacritized_text`](https://huggingface.co/datasets/TigreGotico/arabic_diacritized_text)
is an aggregate of many public diacritized-Arabic sources, with
train/test/val splits. See [§8](08-models-and-benchmarks.md) for the
caveat that all models likely overlap this data.

## This library's license

The wrapper code, meaning everything under `text2tashkeel/` that is not a
bundled model file, plus `docs/`, `examples/`, `tests/`, and `benchmarks/`,
is offered under the Apache-2.0 license. The bundled model files remain
under their respective upstream licenses and authors as listed above (the
`bilstm` and `libtashkeel` weights are MIT, both Apache-2.0-compatible).
See each source for details before redistribution.

`rawi-fasih` and `barq` are GPL-3.0 and are not in the wheel. A program
that ships them, or that ships a product built on the `barq` library, must
meet the GPL-3.0 terms.

If you use this project in research or a product, credit the model authors
above: TigreGotico for the rawi family, Zain Mahmood for `bilstm`,
Musharraf Omer for `libtashkeel`, Abjad AI for `catt-int8` and `catt-ed-int8`, Ahmad Barqawi for
`shakkala-int8`, Riad Assoum for `rawi-fasih`, and
PlanetBlindTech for `barq`.

---
[← Glossary](06-glossary.md) · [Home](index.md) · [Next →](08-models-and-benchmarks.md)
