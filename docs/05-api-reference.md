# 5. API reference

The public surface is intentionally small: one class, two functions, and a
CLI. Every module with a leading underscore (`text2tashkeel._registry` and
the others) is private and may change.

## `text2tashkeel.available_models() -> list[str]`

The model names you can pass to `Diacritizer`:

```python
>>> available_models()
['bilstm', 'bilstm-int8', 'rawi', 'rawi-int8', 'rawi-v2', 'rawi-v2-int8',
 'rawi-v3', 'rawi-v3-int8', 'libtashkeel',
 'bilstm+rawi', 'bilstm+rawi-int8', 'libtashkeel+rawi',
 'libtashkeel+rawi-int8', 'bilstm-int8+rawi-int8', 'bilstm+libtashkeel+rawi',
 'bilstm+libtashkeel+rawi-int8', 'rawi-v2+rawi', 'rawi-v2+rawi-int8',
 'rawi-v2-int8+rawi-int8',
 'rawi-v2+rawi-v3', 'rawi-v2-int8+rawi-v3-int8',
 'rawi-ensemble',
 'rawi-fasih', 'barq']
```

Gated-ensemble names spell out the combination: `gate(+gate)+value`. The
last model is the value model and decides which mark applies. The rest are
gates and decide where a mark applies, OR-combined. See
[Models and benchmarks](08-models-and-benchmarks.md) for what each model is,
the [full report](10-benchmark-report.md) for accuracy, latency, and size,
and [Combining models](09-combining-models.md) for the gating method.

`available_models(bundled_only=True)` returns only the models whose weights
ship in the wheel (the INT8 singles plus the stitched flagship). These run
offline with no download. The fp32 variants are fetched from Hugging Face
on first use when the `hf` extra is installed (`pip install
text2tashkeel[hf]`). Without it, requesting one raises a
`FileNotFoundError` naming the model's Hugging Face repo.

`text2tashkeel.EXTERNAL` is the set of third-party names, `rawi-fasih` and
`barq`. They download from their GitHub repositories on first use; see
[Third-party models](12-install-models-cli.md#third-party-models).

## `text2tashkeel.register_model(name, onnx_path, vocab_path=None, *, arch="rawi", threshold=0.5)`

Register a model from your own files, such as one trained on a different
corpus, so `Diacritizer(name)` can use it.

| Parameter | Notes |
|-----------|-------|
| `name` | the model name to register (reusing a name overrides it) |
| `onnx_path` | your exported ONNX |
| `vocab_path` | matching vocab JSON (`char_to_idx`/`diac_to_idx` for `rawi`/`rawi-v3`/`stitched`, maps JSON for `libtashkeel`, omit for `bilstm`) |
| `arch` | decode to use: `"rawi"` (single head), `"rawi-v3"`/`"two-head"`, `"stitched"`, `"bilstm"`, `"libtashkeel"` |
| `threshold` | presence threshold for two-head models (default 0.5) |

```python
from text2tashkeel import register_model, Diacritizer
register_model("my-rawi", "my_model.onnx", "my_vocab.json", arch="rawi")
Diacritizer("my-rawi").diacritize("نص عربي")
```

## `text2tashkeel.Diacritizer`

```python
Diacritizer(model="rawi-ensemble", providers=["CPUExecutionProvider"])
```

A reusable diacritizer holding one onnxruntime session.

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `model` | `str` | `"rawi-ensemble"` | a name from `available_models()` |
| `providers` | `list[str]` | `["CPUExecutionProvider"]` | e.g. `["CUDAExecutionProvider", "CPUExecutionProvider"]` if you have GPU ORT |
| `waqf` | `bool` | `False` | drop the case and mood endings, for speech |
| `preserve_orthography` | `bool \| None` | on | the model cannot change a hamza or a madda that the text spells |
| `respect_existing` | `bool \| None` | on | the model cannot overwrite a mark that the text has |
| `allow_restoration` | `bool \| None` | off | the model can add a hamza to a letter that has none, such as `أ` for a bare `ا` |

With the default constraints, the output with all Arabic marks removed is
equal to the input with all Arabic marks removed. To let the model restore a
hamza, pass `allow_restoration=True`.

`text2tashkeel.UNCONSTRAINED` is the set of models with no constraint
decoder. These models can change a letter of the input, and a constraint
flag on them raises `ValueError`:

```python
>>> sorted(UNCONSTRAINED)
['barq', 'bilstm', 'bilstm-int8', 'catt', 'catt-ed', 'catt-ed-int8',
 'catt-int8', 'libtashkeel', 'rawi-v2+rawi-v3', 'rawi-v2-int8+rawi-v3-int8',
 'rawi-v3', 'rawi-v3-int8', 'shakkala', 'shakkala-int8']
```

An ensemble takes the constraints of its value model, so `bilstm+rawi` has
the constraint decoder and `rawi-v2+rawi-v3` does not.

A bad `model` name raises `ValueError`. The onnxruntime session builds
lazily on first use, so constructing a `Diacritizer` is cheap. The cost is
paid on the first `diacritize` call.

```python
Diacritizer("libtashkeel")        # pick a model
Diacritizer("bilstm-int8")        # the small quantized model
```

### `.diacritize(text: str) -> str`

Diacritize one sentence or string. This strips any existing marks first, so
it is safe to pass already-diacritized text, which is then re-diacritized.
It returns NFC-normalized output. An empty or whitespace-only input returns
itself.

```python
from text2tashkeel import Diacritizer
d = Diacritizer()
d.diacritize("نص عربي")     # 'نَصَّ عَرَبِي'
d("نص عربي")                # __call__ is an alias for .diacritize
```

Process one sentence per call. Do not pad and batch (see
[batching](04-inference-pipeline.md#batching)). For throughput, run
multiple calls across threads, since onnxruntime releases the GIL during
inference.

### `.backend`

The internal backend object for the chosen model. Its `.sess` attribute is
the underlying `onnxruntime.InferenceSession`, useful for advanced needs
such as raw logits or custom decoding. Each model has a different ONNX I/O
signature (rawi: `input → output`, rawi-ensemble: `input → gated_cls`,
`bilstm`: `input_ids → logits`, `libtashkeel`: three inputs). See
[the inference page](04-inference-pipeline.md#42-the-onnx-contract) and
`examples/06_raw_onnx.py`.

```python
d = Diacritizer("bilstm")
sess = d.backend.sess
import numpy as np
ids = np.array([[14, 9, 11]], dtype=np.int64)               # (batch, seq_len)
logits = sess.run(["logits"], {"input_ids": ids})[0]        # (batch, seq_len, 15)
```

## `text2tashkeel.diacritize(text, model="rawi-ensemble") -> str`

A module-level convenience function that uses a shared, lazily created
default `Diacritizer` per model name. It suits quick scripts.

```python
from text2tashkeel import diacritize
diacritize("هذا كتاب مفيد")
diacritize("هذا كتاب مفيد", model="libtashkeel")
```

For repeated use in long-running services, construct your own
`Diacritizer` instead, so you control the model and providers.

## CLI

Installed as the `text2tashkeel` command (and runnable as `python -m
text2tashkeel`).

```bash
text2tashkeel "الحمد لله رب العالمين"     # argument
echo "محمد رسول الله" | text2tashkeel      # stdin, line by line
text2tashkeel < input.txt > output.txt     # file via redirection
```

It diacritizes each input line and prints the result. Blank lines pass
through unchanged.

## Internals (private, for the curious)

In the private modules of `text2tashkeel`:

| Name | What it is |
|------|------------|
| `_baselines._strip(text)` | NFC-normalize and remove the tashkeel marks |
| `_baselines._BILSTM_C2I` | bilstm's 54-symbol vocabulary (must match the trained tokenizer) |
| `_baselines._BILSTM_ID2LABEL` | bilstm's class index (0 to 14) → diacritic string |
| `_baselines._BilstmBackend` / `_rawi._RawiBackend` / `_baselines._LibtashkeelBackend` | the per-model encode/decode logic |
| `_registry.build_backend(name)` | construct (and cache) a backend by name |

`tests/test_vocab.py` covers these vocabulary tables, because a mismatch
would silently corrupt every prediction. `tests/test_upstream_parity.py`
pins the ports to their upstream reference outputs.

---
[← Inference pipeline](04-inference-pipeline.md) · [Home](index.md) · [Next →](06-glossary.md)
