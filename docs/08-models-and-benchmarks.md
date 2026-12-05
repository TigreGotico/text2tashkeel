# 8. Models and benchmarks

`text2tashkeel` is a utility for lightweight Arabic diacritization: a single
small API over a set of interchangeable ONNX models. You pick the model (or
gated ensemble) that fits your accuracy, speed, or size budget, and the
library handles tokenization, normalization, and decoding. This page
explains how the bundled models differ and how they score, and, just as
importantly, why those scores need care when you read them.

## 8.1 The bundled models

Nine base models come from three independent projects, plus their INT8
quantizations:

| Name | Size | Architecture | Origin | Constraint decoder |
|------|------|--------------|--------|------|
| `rawi-v2` | ~9.7 MB | BiLSTM, 75-class (NFD), calibrated single model | [TigreGotico/rawi](https://huggingface.co/TigreGotico/rawi) | yes |
| `rawi-v2-int8` | ~2.5 MB | same, INT8 (lossless), lean single model | quantized here | yes |
| `rawi-v3` | ~9.8 MB | two-head: presence (where) plus value (which) | [TigreGotico/rawi-v3](https://huggingface.co/TigreGotico/rawi-v3) | no |
| `rawi-v3-int8` | ~2.5 MB | same, INT8 (lossless) | quantized here | no |
| `bilstm` | ~18 MB | BiLSTM + Bahdanau attention | [Z-Mahmood](https://github.com/Z-Mahmood/arabic-diacritizer-public-release) | no |
| `bilstm-int8` | ~4.5 MB | same, INT8-quantized | quantized here | no |
| `rawi` | ~9.8 MB | BiLSTM V1, 73-class (over-marks) | [TigreGotico/rawi](https://huggingface.co/TigreGotico/rawi) | yes |
| `rawi-int8` | ~2.5 MB | same, INT8 (lossless) | quantized here | yes |
| `libtashkeel` | ~4.8 MB | char+hint encoder, length-masked | [mush42/libtashkeel](https://github.com/mush42/libtashkeel) | no |
| `rawi-fasih` | ~9.8 MB | rawi-v3 fine-tuned on modern text, class output | [riadassoum/Fasih](https://github.com/riadassoum/Fasih) (GPL-3.0, downloads on first use) | yes |
| `barq` | ~5.5 MB model, ~0.7 MB library | statistical and morphological decoder with a quantized neural model, native code | [PlanetBlindTech/barq](https://github.com/PlanetBlindTech/barq) (GPL-3.0, downloads on first use) | no |

The attention memory of `bilstm` grows with the square of the input length.
text2tashkeel runs an input of at most 400 characters in one call. It splits
a longer input after white space into cores of at most 300 characters, and
runs the model on each core with up to 100 characters of context on each
side. On the 62 sentences of `ours-test-sample` with 400 to 1,200 characters,
`bilstm-int8` has a DER of 7.335% with cores and 7.122% in one call. A word
longer than 300 characters splits at 300.

Gated ensembles are also available, named `gate(+gate)+value` (the last
model is the value model and decides which mark, the rest are gates and
decide where), including the flagship default `rawi-ensemble` (rawi-v2
gates, rawi-v3 values, stitched into one ONNX). See
[§9](09-combining-models.md) for how gating works and the
[full report (§10)](10-benchmark-report.md) for everything scored.

A model with a constraint decoder keeps each letter of the input by default.
A model with no constraint decoder is in `text2tashkeel.UNCONSTRAINED` and
can change a letter, for example `آ` to `أ`. An ensemble takes the
constraint decoder of its value model. See the
[API reference](05-api-reference.md#text2tashkeeldiacritizer) for the flags.

The single models are not one model trained several times. They come from
three independent projects with different tokenizers, label schemes,
normalization, and training data, so they legitimately disagree on hard
words. Full attribution is on the [credits page](07-credits-and-license.md).

The rawi family:

- `rawi` (V1) is a value model. A one-line training bug (its null-mark
  class shares the padding index the loss ignores) means it is scored only
  on marked positions, so it predicts the right mark (best DER\*) but
  marks nearly everywhere (over-marks). `rawi-v2` fixes this. V1 stays
  useful as an ensemble value model. See
  [§9.3](09-combining-models.md#93-why-rawi-v1-over-marks) for the full
  story.
- `rawi-v2` is a calibrated single model: 2.29% DER, 8.33% WER on the full
  test split. `rawi-v2-int8` (2.5 MB) is the lean single-model option.
- `rawi-v3` has a two-head architecture (presence head decides where, value
  head decides which). Its value head reaches 2.92% DER\*.
- `rawi-ensemble` is the flagship and default: rawi-v2 gates, rawi-v3
  values, one stitched ONNX, scoring 2.03% DER and 7.49% WER. See
  [§9.6](09-combining-models.md#96-the-rawi-family-and-the-flagship) for
  the full family picture.

```python
from text2tashkeel import Diacritizer, available_models
available_models()                       # the current set; grows over time
Diacritizer().diacritize("بسم الله الرحمن الرحيم")              # default rawi-ensemble (2.03%)
Diacritizer("rawi-v2-int8").diacritize("بسم الله الرحمن الرحيم")  # lean single model
```

## 8.2 The contamination caveat: read this before the numbers

The benchmark corpus,
[`TigreGotico/arabic_diacritized_text`](https://huggingface.co/datasets/TigreGotico/arabic_diacritized_text),
is an aggregate of many public diacritized-Arabic sources (Tashkeela and
others). This matters for one important reason:

> The asymmetry actually favors the other models, not rawi. `rawi`/`rawi-v2`
> were trained only on the train split and never saw `test.txt`. The test
> set is provably held out for them. The training data of the external
> models is not known (CATT trains on its own released `dataset.zip`,
> others vary). Since this corpus aggregates well-known public sources,
> those models may have test sentences in their training data, which would
> inflate their scores, not rawi's. If anything, rawi competes here with a
> handicap, and any contamination bias runs against it, not for it.

The overlap is measured in section 10.5: 1.7% of the test appears in
rawi-v2's train, versus 5.1% in CATT's train, so rawi-v2 is the less-exposed
model on this set. The more important finding is that bare-sentence overlap
is not label memorization: rawi-v2 scores the same on a 72%-overlapping set
as on a 0%-overlapping one, because the same skeleton is vocalized
differently across sources. The real driver of these numbers is
distribution match, not sentence contamination. This has consequences:

- Absolute DER measures fit to this corpus's style and convention.
  Real-world DER on unseen, out-of-domain text (dialect, novel prose, a
  different editorial convention) is higher for all models. See the
  cross-corpus split in section 10.5.
- rawi-v2's win here is a "best on the broad aggregate" claim, not a
  universal one. On CATT's own narrow test, CATT dominates. Each model wins
  on its home distribution.
- A genuinely neutral comparison needs a test set that is no model's home
  turf, scored with one convention. This is an open problem, detailed in
  [§10.5](10-benchmark-report.md#105-external-comparison-catt-and-why-cross-corpus-der-is-slippery).

## 8.3 Two error rates, because "DER" is ambiguous

Different projects define their headline number differently, so two
metrics are computed identically for every model:

- DER (all): the wrong-mark fraction over all base characters. This is the
  strict, standard definition, used by the `bilstm` project. It counts
  "no mark" positions, which are easy, so this number looks low.
- DER\* (marked): the wrong-mark fraction over only the characters that
  carry a mark in the gold text. This mirrors `rawi`'s training metric
  (`mask = diacritics != 0`) and is much stricter per position. A model can
  have a low DER but a high DER\* if it mostly errs on the hard, marked
  positions.

Reporting both prevents an apples-to-oranges comparison. For example,
`rawi`'s model card cites about 2.96% on a marked-positions accuracy basis,
which is not the same quantity as strict DER.

WER, word error rate, is also reported: the fraction of words with any mark
wrong.

## 8.4 Results

The full 16-model table, with accuracy, latency, and size on the entire
817k-sentence test split, is in the
[benchmark report (§10)](10-benchmark-report.md), with Pareto plots.
Headline: the default `rawi-ensemble` (2.03% DER, about 2 ms, 4.9 MB single
stitched ONNX) is the flagship. `rawi-v2-int8` (2.30%, about 1 ms, 2.5 MB)
is the lean single-model option. Re-read section 8.2 before interpreting
these numbers. The rest of this page covers two cross-cutting findings.

### Quantization is architecture-dependent

INT8 dynamic quantization is not uniformly lossy. It depends on the model:

| Model | fp32 → int8 DER | verdict |
|-------|-----------------|---------|
| `rawi` (plain BiLSTM, no attention) | 18.34% → 18.33% | lossless, and `bilstm+libtashkeel+rawi-int8` matches its fp32 twin (3.99% full-test†) |
| `bilstm` (BiLSTM + attention) | 4.95% → 12.89% | lossy — attention matmuls are quant-sensitive |

† Measured before the constraint flags existed. This ensemble keeps human
marks and hamza or madda letters by default, and the scorer does not count
restored hamza or madda.

So `rawi-int8` is a free win, shrinking from 9.8 to 2.5 MB (use it as the
ensemble's value model for a smaller footprint at no accuracy cost).
`bilstm-int8` is worth using only when size truly outweighs accuracy. The
external CATT transformer also quantizes cleanly. Its EO encoder shrinks
from 78 to 21.6 MB and runs faster (49 to 72 sentences per second) for a
+0.03% DER hit, confirming that attention-free LSTMs and transformers
quantize well, while the specific BiLSTM+Bahdanau combination in `bilstm`
is the outlier.

The full accuracy, latency, and size trade-off, the point of a
model-picker utility, is laid out with Pareto plots in the
[benchmark report (§10)](10-benchmark-report.md).

> External baseline: CATT. [CATT](https://github.com/abjadai/catt) (a 2024
> character transformer) was exported to ONNX and benchmarked both on this
> project's test (EO: 4.27% DER) and on its own test (EO: 0.35% DER). The
> gap is the point: each model is near-best on its home distribution.
> rawi-v2 leads on the broad aggregate, and CATT leads on its narrow
> classical set. Bare-sentence overlap between corpora does not transfer
> as memorization, because of different vocalization conventions. There is
> no clean cross-corpus winner overall. Full analysis with
> overlap measurements and plots is in
> [§10.5](10-benchmark-report.md#105-external-comparison-catt-and-why-cross-corpus-der-is-slippery).

For quick local runs, [`benchmarks/benchmark.py`](../benchmarks/benchmark.py)
streams a capped sample per split (`--limit N`, or `-1` for everything).

## 8.5 Reproduce

```bash
pip install -e ".[bench]"
python benchmarks/quantize.py                         # rebuild the int8 model
python benchmarks/benchmark.py --limit 15000          # or --limit -1 for full splits
```

---
[← Credits and license](07-credits-and-license.md) · [Home](index.md) · [Next →](09-combining-models.md)
