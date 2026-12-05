# Run rawi-ensemble in loom

<!-- agent-hint:
covers: the loom GGUF export of rawi-ensemble, the host harness, the parity check
source: tools/loom/
generated: no
verify: pytest -q tests
see: 08-models-and-benchmarks.md
note: tools/loom holds the exporter, the host harness and the parity check. tests/test_export_rawi_loom.py skips when loom-exporter is not installed. The export uses the projected sweep of loom.cpp ADR-144 (`loom.run_bi_recurrent_pair_and_retain`), which the engine has from 1.0.0.
-->

[loom.cpp](https://github.com/loom-ai-org/loom.cpp) runs a model from one GGUF file that holds the graphs, the weights and a Lua driver. `tools/loom/` exports `rawi-ensemble` (rawi-v2 decides where a mark goes, the rawi-v3 value head decides which mark) to that format, builds a small host program, and checks the result against the ONNX models.

## What the GGUF holds

- 16 graphs. For each of rawi-v2 and rawi-v3: the embedding, two BiLSTM layers, and the head (`v2_head`, `v3_value`). A BiLSTM layer is three graphs: the input projection for the whole sequence, a forward cell and a backward cell.
- A driver. `infer({tokens = ids})` returns `gated_logits`: T × 75 numbers, row-major. Where rawi-v2 predicts no mark, class 0 gets the highest value. The argmax per character is the `rawi-ensemble` class.
- The driver computes the input half of the gates once for each layer, then runs the cells with `loom.run_bi_recurrent_pair_and_retain`. loom engine 1.0.0 and later have this binding.

The input is the rawi tokenization: NFD, then remove symbols (category So) and combining marks (category Mn), then map each character with `char_to_idx` from `TigreGotico/rawi-v2` `rawi_v2.vocab.json`. The host program keeps text processing out of loom: it reads ids and writes logits.

## Export

1. Install the extra and loom-exporter:

   ```bash
   pip install --pre "text2tashkeel[loom]"
   pip install -e <path to a loom-exporter checkout>
   ```

2. Export. The script downloads the two PyTorch checkpoints from the Hub.

   ```bash
   python tools/loom/export_rawi_loom.py rawi_ensemble.f32.gguf --quantize F32
   ```

   `--quantize` takes `F32`, `F16` or `Q8_0_PC`.

## Check parity and speed

1. Build the host program against a loom.cpp checkout:

   ```bash
   cmake -B build -S tools/loom/host -DLOOM_CPP=<path to loom.cpp> -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j
   ```

2. Compare with the fp32 ONNX models on the test split of `TigreGotico/arabic_diacritized_text`:

   ```bash
   python tools/loom/parity.py rawi_ensemble.f32.gguf --host build/rawi_run --limit 1000
   ```

   The script prints the number of characters whose class differs and the time per sentence. It exits with 1 when a character differs.

## Results

1,000 sentences of the test split, 60,393 characters:

| GGUF weights | characters that differ from fp32 ONNX |
| :--- | ---: |
| F32 | 0 |
| F16 | 1 |

The F16 difference comes from the F16 weights. For timings, see ADR-144 in the loom.cpp `docs/adrs` folder.

---

[← Install, models and CLI](12-install-models-cli.md) · [Home](index.md) · [Score a model on a regression set →](14-regression-suite.md)
