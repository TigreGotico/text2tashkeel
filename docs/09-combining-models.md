# 9. Combining models: where and which

Diacritization splits into two decisions: where a mark goes (the mark or
no-mark choice) and which mark it is. The default `rawi-ensemble` assigns
each decision to the model that is best at it: rawi-v2-int8 decides where,
and the value head of rawi-v3-int8 decides which. Read [§8](08-models-and-benchmarks.md)
first. This page builds on the DER / DER\* diagnostic defined there. All
numbers are on the full 817k held-out `test.txt`. The
[contamination caveat](08-models-and-benchmarks.md#82-the-contamination-caveat-read-this-before-the-numbers)
applies throughout.

## 9.1 Two ways to be wrong

A diacritizer errs either by omitting or mis-marking a position that
carries a mark (this hurts both DER and DER\*), or by placing a spurious
mark on a position that should stay bare (this hurts DER but not DER\*,
since DER\* scores only gold-marked positions). The gap between the two
rates fingerprints the failure mode:

| Model | DER (all) | DER\* (marked) | reading |
|-------|-----------|----------------|---------|
| bilstm | 4.8% | 4.9% | balanced, no bias |
| libtashkeel | 7.0% | 8.0% | balanced |
| rawi-v3 | 3.07% | 2.92% | best at which mark |

A DER\* that is lower than DER is the signature of a value model: its
marked-position competence is high, but it places extra marks on positions
the gold leaves bare. A model with that profile is ideal as the value half
of the where and which split.

## 9.2 What the gap means downstream

Which rate matters depends on what consumes the output:

- Text-to-speech or pronunciation (the phoonnx use case): the synthesizer
  reads every character, so a spurious mark is an audibly wrong vowel, as
  bad as a missing one. DER (all) is what you hear.
- Reading aid or learner display: spurious marks are visual noise, usually
  still readable. Missing marks on ambiguous words hurt more.
- Grammatical correctness (i'rab): best tracked by WER.
- Search or indexing that strips diacritics: none of it matters.

For anything a human or a TTS engine consumes, DER (all) and WER are what
matter, so a usable model must get both where and which right.

## 9.3 The rawi family and the flagship

The rawi line provides both halves of the where and which split, and the
most accurate model combines them. On the full 817k test split:

| model | DER (all) | DER\* (marked) | WER | role |
|-------|----------:|---------------:|----:|------|
| `rawi-v2` | 2.29% | 3.37% | 8.33% | calibrated single model |
| `rawi-v3-int8` | 3.04% | 2.93% | 11.89% | two-head, value head is best which |
| `rawi-ensemble` | 2.03% | 2.94% | 7.49% | the flagship, int8, one stitched ONNX |

`rawi-v2` is a calibrated single model: it decides where well. Its INT8
form `rawi-v2-int8` (2.5 MB) is the lean single-model option.

rawi-v3 is one network with two heads over a shared BiLSTM: a binary
presence head (where) and a 75-class value head (which), combined at
inference as `sigmoid(presence) > 0.5 ? value.argmax : no-mark`. Its value
head has the best DER\* (2.92%) of any model, the strongest which-mark
predictor, while its presence head alone is a weaker gate than rawi-v2's,
so standalone it trails V2.

The flagship pairs them by their strengths: rawi-v2-int8 decides where, and
the value head of rawi-v3-int8 supplies which, reaching 2.03% DER and 7.49%
WER, the best in the package. INT8 is lossless here (attention-free LSTMs).
Because rawi-v2 and rawi-v3 share one vocabulary, the pairing stitches into
a single ONNX graph
([`tools/build_ensemble_v2v3_onnx.py`](../tools/build_ensemble_v2v3_onnx.py)):
one input, one `session.run`. It ships as the default `rawi-ensemble`
(`TigreGotico/rawi-ensemble`, 4.9 MB).

About 60.5% of base characters in this data carry a mark, so a perfect
where decision with rawi-v3's DER\* would reach roughly 2.92% x
0.605, about 1.86% DER (all). The flagship at 2.03% is close to that
ceiling, leaving the remaining headroom in the where decision.

## 9.4 Using the ensemble

`Diacritizer()` with no argument is the flagship. The numbers of every model
are in [§10](10-benchmark-report.md).

```python
from text2tashkeel import Diacritizer
Diacritizer().diacritize("العلم نور والجهل ظلام")  # 'العِلْمُ نُورٌ وَالجَهْلُ ظَلَامُ'
```

```bash
text2tashkeel "بسم الله الرحمن الرحيم"          # flagship default
text2tashkeel -m rawi-v2-int8 "محمد رسول الله"   # lean single model
```

## 9.5 Stitching the ensemble into one ONNX graph

Because rawi-v2 and rawi-v3 share one vocabulary, the two model graphs and
the gating math merge into a single graph with one input:

```
input → [ rawi-v2 → argmax ]            ─(≠0 ? mark : 0)─┐
                                                          ├→ gated_cls
input → [ rawi-v3 → value head → argmax ] ───────────────┘
```

[`tools/build_ensemble_v2v3_onnx.py`](../tools/build_ensemble_v2v3_onnx.py)
builds both fp32 and int8 forms.

The single ONNX graph is for self-contained, portable deployment, not
speed. The gating lives in the graph, so any onnxruntime (web, C++, Rust,
mobile) runs it without reimplementing the gate. Single-thread latency
is about 2 ms per sentence, about twice the 1 ms single model. The two LSTM branches run sequentially even
with inter-op parallelism, and the orchestration the stitch removes is
negligible. What stays outside the graph is tokenization and
detokenization: ONNX has no Unicode NFC/NFD normalization or category
filtering, so text-to-ids and class-to-mark mapping remain about 50 lines
of host code. It is tokens in, gated classes out, not text in, text out.

## 9.6 Caveats

- Cost: the ensemble runs two LSTM branches per sentence. Use a single
  model (`rawi-v2-int8`) if latency-bound.
- Contamination: the corpus overlaps the models' training data, so
  absolute numbers are optimistic.

## 9.7 Reproduce

```bash
pip install -e ".[bench]"
python tools/build_ensemble_v2v3_onnx.py --int8 -o ens.onnx   # stitch + verify
```

---
[← Models and benchmarks](08-models-and-benchmarks.md) · [Home](index.md) · [Next →](10-benchmark-report.md)
