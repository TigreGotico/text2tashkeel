# 4. Inference pipeline (string in, string out)

<!-- agent-hint:
covers: the path from a string to a vowelled string, the ONNX contract, batching, INT8
source: text2tashkeel/_rawi.py, text2tashkeel/_hub.py
generated: no
verify: pytest -q tests/test_docs.py
see: 05-api-reference.md, 03-architecture.md
-->

This page traces the exact path a sentence takes through the library, names
the tensor shapes, and explains two practical points: batching and INT8.

## 4.1 The five steps in code

`Diacritizer.diacritize(text)` normalizes the text, runs the model, and
re-applies the predicted marks. For a single rawi model (`_RawiBackend` in
`text2tashkeel/_rawi.py`):

```python
bare = "".join(c for c in nfd_drop_symbols(text)      # ① NFD, drop symbols + marks
               if category(c) != "Mn")
ids  = [[char_to_idx.get(c, UNK) for c in bare]]      # ② letters → integer IDs
cls  = session.run(["output"], {"input": ids})[0][0].argmax(-1)   # ③ run ONNX
out  = "".join(ch + (idx_to_diac[c] if is_letter(ch) else "")     # ④ attach marks
               for ch, c in zip(bare, cls))
return nfc(out)                                       # ⑤ recompose to NFC
```

| Step | What happens | Shape |
|------|--------------|-------|
| ① normalize | NFD, drop symbol chars (`So`) and existing marks (`Mn`) → bare base letters | `str` |
| ② encode | each character → its vocab ID (unknown → `<UNK>`=1) | `(1, N)` int64 |
| ③ run | the ONNX model scores each diacritic class per letter | `(1, N, C)` float32 |
| ④ argmax + attach | top class per letter → its mark, attached to the base letter | — |
| ⑤ recompose | NFC-normalize the result | `str` |

`N` is the number of base characters, and `C` is the class count (75 for
rawi, 15 for bilstm). There is one prediction per base character, so the
alignment never drifts. The default `rawi-ensemble` follows the same shape: the
constraints mask its `gated_logits` output before the argmax, and step 3 is one
`session.run` over the fused graph. A bare ا or ٱ (`ALIFS`) takes no
class with a shadda; an alif with a hamza can take one. On a letter with no hamza or madda and restoration off, each
class with a hamza or a madda gives its logit to the class with the same vowel and
neither, so the vowel of the model stays when the mask removes the hamza or madda.

`rawi-fasih` returns only a class (output `gated_cls`), not scores, so the
constraints apply after the decision. `orthography.project_class` keeps the vocalic marks of the class
and puts in the orthographic marks of the source. When no class spells that
combination, it takes the nearest class that the constraints allow: the class
with the fewest marks added or removed, then the shortest class, then the
lowest class id. The result is a class from `allowed_classes`, so a written
hamza or madda stays in the output. A mark set that no class spells, such as
a hamza above and a hamza below on one letter, keeps the model's class.

### The gate in the logits {#gate}

Both gated models give `.logits()` rows in which the gate is in class 0.
`rawi-ensemble` reads the `gated_logits` output of the stitched file: the
rawi-v3 value logits, with class 0 set to `v0 + relu(max - v0 + 1)` where the
argmax of rawi-v2 is class 0. `rawi-v3-int8` applies the same rule in Python
where the sigmoid of the presence head is at most 0.5. The argmax of
`gated_logits` is `gated_cls` on each character. The other classes keep the
scores of the value head.

`rawi-v3-int8` (`_RawiV3Backend`) has two outputs. The presence head decides
which letters get a mark, and the value head decides which mark. The
constraints mask the value logits before the argmax, as for `rawi-v2`
(see `text2tashkeel/orthography.py`). A letter that keeps a written mark under
the constraints gets a mark, whatever the presence head gives: a letter with a
written hamza or madda when `preserve_orthography` is on, and a letter with
written vowel marks when `respect_existing` is on.

## 4.2 The ONNX contract

Each model carries only the network. Tokenization and mark-application stay
in Python. The signatures differ slightly:

| Model | input | output |
|-------|-------|--------|
| rawi-v2 | `input` int64 `(batch, seq)` | `output` float32 `(batch, seq, C)` |
| rawi-v3-int8 | `input` | `presence (batch, seq)`, `value (batch, seq, 75)` |
| rawi-ensemble | `input` | `gated_cls` int64 `(batch, seq)`, `gated_logits` float32 `(batch, seq, 75)` |
| bilstm | `input_ids` | `logits` float32 `(batch, seq, 15)` |

Both axes are dynamic, so any length works without re-exporting. Keeping the
math in ONNX, which is portable to C++, Rust, browsers, and mobile, and
keeping the text bookkeeping in the host language, is a deliberate design
choice.

## 4.3 Batching: read this before you try to speed it up {#batching}

It is tempting to pad many sentences to a common length and run them as one
`(batch, seq)` tensor. Do not do this. The encoders are unmasked. The
bidirectional LSTM's reverse pass reads the padding before it reaches the
real letters, and `bilstm` also attends over all positions with no
padding mask. So `<PAD>` tokens leak into real positions' context and
change the predictions.

The rule:

- Process one sentence per call. `Diacritizer.diacritize` does exactly this.
- To go faster, run several single-sentence calls in parallel threads
  (onnxruntime releases the GIL during `run`), or across processes.
- Do not pad and stack variable-length sentences into one batch.

See [`examples/05_batch_safely.py`](../examples/05_batch_safely.py) for the
safe pattern.

## 4.4 INT8 {#int8}

The three models in the wheel are INT8: `rawi-ensemble`, `rawi-v2-int8` and `rawi-v3-int8`. INT8 keeps the weights as 8-bit integers, not 32-bit floats. The files are about 4 times smaller. Dynamic quantization makes them.

The registry keeps `rawi-v2-int8` next to the fp32 `rawi-v2` because its strict DER is within 0.05 points of it. This is the only model with both forms in the registry. `rawi-ensemble`, `rawi-v3-int8`, `shakkala-int8`, `catt-int8` and `catt-ed-int8` have no fp32 form in the registry. The attention layers of `bilstm` lose accuracy under INT8, so the registry has only the fp32 `bilstm`.

```python
from text2tashkeel import Diacritizer
Diacritizer()                  # rawi-ensemble, INT8, the default
Diacritizer("rawi-v2-int8")    # one INT8 network, the smallest file
```

## 4.5 Metrics {#metrics}

The scores use these metrics (lower is better):

- Strict DER (Diacritic Error Rate): the Arabic letters whose marks differ from the gold marks, divided by all Arabic letters.
- Sukun-free DER: the same, but a sukun and no mark are equal. See [§8.4](08-models-and-benchmarks.md#84-strict-and-sukun-free-der).
- WER (Word Error Rate): the words with one or more wrong letters, divided by all words.

The order of shadda and vowel on a letter does not matter. [Score a model on a regression set](14-regression-suite.md#how-a-letter-is-scored) gives each rule.

---
[← Architecture](03-architecture.md) · [Home](index.md) · [Next →](05-api-reference.md)
