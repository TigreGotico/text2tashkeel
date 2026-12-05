# Training notebooks for the rawi models

This folder has the training notebooks of the `rawi` models. The notebooks are
not executed. Training uses the `TigreGotico/arabic_diacritized_text` corpus on a
GPU. The config of each notebook gives the settings.

| Notebook | Content |
|----------|---------|
| [`rawi_v1_train.ipynb`](rawi_v1_train.ipynb) | The released V1, with notes that show the training defect. |
| [`rawi_v2_train.ipynb`](rawi_v2_train.ipynb) | The V1 defect, corrected. Padding uses `-100`, not `0`. The loss counts the letters that have no mark, and the model learns to write no mark. |
| [`rawi_v3_train.ipynb`](rawi_v3_train.ipynb) | One encoder with two heads: a presence head (where) and a value head (which). |

## The V1 defect

In V1, the class "no mark" and the padding value both use index `0`. The loss is
`CrossEntropyLoss(ignore_index=0)`. Thus the loss ignores the padding and also
each letter with no mark. The model does not learn to write no mark, and it
writes too many marks. Its accuracy on the marked letters is high (DER\* about
3%), but its DER on all letters is about 18%.
[§8.2](../docs/08-models-and-benchmarks.md#82-the-default-rawi-ensemble) shows
how `rawi-ensemble` adds a separate gate for where to write a mark.

## V2: the correction

V2 has three changes:

1. The padding targets use `-100`.
2. The loss is `CrossEntropyLoss()` with the default `ignore_index=-100`.
3. The metric counts all real letters.

Class 0 gets a gradient, so the model learns where to write no mark.

## V3: two heads

V3 splits the task in the same way as the ensemble, in one trained model:

- The presence head learns on all real letters. It decides where to write a mark.
- The value head learns on the marked letters only. It decides which mark to write.

At inference, the presence head selects the letters, and the value head gives
the mark for each selected letter.

To add a trained `rawi-v2` or `rawi-v3` checkpoint, export it to ONNX and add it
to the model registry of `text2tashkeel` with `register_model`.
