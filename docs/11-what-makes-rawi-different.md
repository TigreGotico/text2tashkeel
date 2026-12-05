# 11. What makes rawi different

<!-- agent-hint:
covers: the 75-class rawi label set, hamza and dagger-alef restoration, the where and which split
source: text2tashkeel/_rawi.py, benchmarks/results/
generated: no
verify: pytest -q tests/test_docs.py
see: 08-models-and-benchmarks.md, 03-architecture.md
-->

rawi is the diacritizer of TigreGotico, and `rawi-ensemble` is the default
model of this package. Two properties make rawi different:

> rawi's neural network is the least novel thing about it. It is a plain
> 2-layer BiLSTM with no attention, the kind of diacritizer people built in
> 2017. What is distinctive is what it predicts (a much wider label space)
> and how the task is factored (separating where a mark goes from which
> mark it is). The novelty is in framing and labels, not layers.

## 11.1 A wider task: rawi restores hamza and the dagger alef, not just vowels

This is the headline feature, and it is worth understanding precisely. A
diacritizer labels each base letter with which marks go on it. The number
of distinct labels is its number of classes. The size of that menu encodes
how much of the task the model owns.

The standard menu is 15 classes. Nearly every diacritizer, including the
bundled [`bilstm`](07-credits-and-license.md#bilstm) and
[`libtashkeel`](07-credits-and-license.md#libtashkeel), and the external
CATT (`catt-int8`),
restores only the standard tashkeel: the three short vowels (fatha a,
damma u, kasra i), sukun ("no vowel"), shadda ("doubled"), the three
tanwin (-an/-un/-in), and the shadda combinations. Enumerate every legal
combination on one letter and you get exactly 15. Within that job it is
complete. Nothing is missing.

rawi's menu is 75 classes, because it also predicts two
marks the 15-scheme treats as already given:

- Hamza, the glottal stop. In writing it rides on a carrier letter as a
  small mark: أ is alef plus hamza-above, إ is alef plus hamza-below, ؤ/ئ
  are waw/ya plus hamza, and آ is alef plus madda. Under NFD (canonical
  decomposition), أ splits into alef plus a combining hamza mark. rawi
  strips that mark on input and learns to put it back.
- The dagger (superscript) alef ٰ, a silent long-a that is almost never
  actually written, in very common words like هٰذا (hādhā, "this") and
  الله (allāh).

rawi normalizes to NFD and treats every combining mark as a target, so its
class list is the set of mark-bundles that actually occur in the corpus, a
much larger set once hamza, madda, and the dagger alef join the vowels and
shadda.

### Is 15 just incomplete? No, it is a different task boundary

Arabic writing has two layers:

1. Spelling (the skeleton): the letters, written permanently. Hamza
   belongs here. أ is the correct spelling. Plain ا is a spelling error.
   So hamza is mandatory, but as part of spelling, like any letter.
2. Diacritics (tashkeel): the short-vowel marks, routinely omitted in
   everyday writing and mentally supplied by the reader. This is the
   layer diacritization exists to restore.

A 15-class model defines its job as "the spelling is already correct, add
the omitted vowels." That is a legitimate, standard definition, and it is
exactly how the benchmark datasets are built. They take fully-marked text
and strip only the tashkeel, leaving the letters and hamzas intact. So the
15-scheme is complete for that input. It simply assumes hamza is handed to
it.

rawi moves the boundary outward for two reasons. First, real text is
messy. Hamza is the most inconsistently written thing in Arabic, since
people type ا for أ/إ on keyboards, in OCR, and in old texts, so restoring
it makes the tool work with input that is not perfectly spelled. Second,
NFD mechanically detaches the hamza from its letter, so rawi has to decide
whether to put it back anyway. The result is part diacritization, part
light spelling repair.

Picture two text-fixers as an English analogy. Tool A: "given
correctly-spelled text, add the stress marks." Tool B: "given sloppy
texting (`dont`, `its`), restore the apostrophes and the stress marks."
Apostrophes are officially part of correct spelling, yet people drop them
constantly. Tool A is not broken for ignoring them. It assumes they are
there. Hamza plays the role of the apostrophe (mandatory spelling, often
dropped in practice), and the dagger alef plays the role of a silent
letter people never bother to write. rawi is Tool B.

### What it looks like

```
Input (bare, no hamza):               اكرم محمد ابراهيم
rawi with allow_restoration=True:     أَكْرَمَ مُحَمَّدٌ إبْرَاهِيمَ      ← hamzas restored (أ, إ)
rawi, default:                        اَكْرَمَ مُحَمَّدٌ ابْرَاهِيمَ      ← marks added, the letters stay
```

The default call keeps the letters of the input. Pass
`allow_restoration=True` to `Diacritizer` to get the restored spelling.

On a plain word with no hamza or dagger alef, such as kataba, كتب becomes
كَتَبَ, the two agree. They diverge exactly where hamza or the silent
long-a is involved.

Two consequences are worth stating plainly: rawi solves a strictly larger
problem, since it can normalize inconsistent hamza, which the 15-class
models structurally cannot, and for the same reason its DER is not
directly comparable to theirs. rawi is graded on extra marks the others
never attempt
([§8.4](08-models-and-benchmarks.md#84-strict-and-sukun-free-der)).

## 11.2 Separating where a mark goes from which mark it is

The second distinctive feature is the factorization design: a position
needs two decisions, does it carry a mark (where) and which mark (which),
and these are best modeled as separable. The rawi family expresses this in
different forms:

<!-- results: model-rows -->

| Model | Set | Strict DER % | Sukun-free DER % | WER % | MB | Where and which |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `rawi-ensemble` | all 10,257 | 2.60 | 2.43 | 8.43 | 4.9 | the rawi-v2 network decides where, the rawi-v3 value head decides which; one INT8 graph |
| `rawi-v2-int8` | all 10,257 | 2.85 | 2.68 | 9.13 | 2.5 | one head decides both |
| `rawi-v3-int8` | first 1,000 | 3.72 | 2.32 | 12.76 | 2.5 | a presence head (where) and a 75-class value head (which) on one BiLSTM |

The set is `ours-test-sample`, which is in the rawi training corpus. Compare
rows with the same "Set" value only. [§8.3](08-models-and-benchmarks.md#83-scores) gives the sources.

The two heads of rawi-v3 combine as `sigmoid(presence) > 0.5 ?
value.argmax : no-mark`. On the first 1,000 sentences, the `rawi-v2` row of
[§8.3](08-models-and-benchmarks.md#83-scores) uses the same set. There,
`rawi-v3-int8` has a lower sukun-free DER than `rawi-v2`, but a higher strict
DER: the presence head is a weaker gate than the rawi-v2 network. `rawi-ensemble` uses the rawi-v2 network as the gate
and the rawi-v3 value head for the mark. [§8.2](08-models-and-benchmarks.md#82-the-default-rawi-ensemble)
shows the graph.

## 11.3 A small network

rawi has no attention, no transformer and no pretrained character model. CATT
has all three. The small network suits a voice pipeline, where the
diacritizer runs before the speech synthesizer:

- 2.5 MB INT8: one BiLSTM forward pass for each sentence.
- INT8 with no measurable loss: the rawi networks have no attention, and
  the INT8 form of a rawi model stays within 0.05 points of strict DER of
  its fp32 form. The other INT8 models have no fp32 form in the registry.
  The attention layers of `bilstm` lose accuracy under INT8
  ([§4.4](04-inference-pipeline.md#int8)).
- onnxruntime only, no torch, in the wheel: it works offline.

The small network has a cost. On each regression set outside the rawi
training corpus, `barq` and `rawi-fasih` have a lower strict DER than
`rawi-ensemble` ([benchmark report](10-benchmark-report.md)).

## 11.4 Comparison with the other models

| | Label set | Architecture | Property |
|---|---|---|---|
| rawi | NFD, 75 classes, restores hamza and dagger alef | BiLSTM; rawi-v3 adds a second head | wider task, where and which split, INT8 with no measurable loss |
| `bilstm` | 15 classes | BiLSTM with Bahdanau attention | attention; INT8 loses accuracy |
| `libtashkeel` | 15 targets | character and hint encoder | takes partial marks as hints |
| CATT | standard tashkeel | character transformer (encoder-only or encoder-decoder) with character-BERT pretraining | larger and slower |

rawi is a small and old network design. Its label set is wider: it restores
the hamza and the dagger alef through NFD labels, which a 15-class model
cannot do. The rawi-v2 network as the where gate and the rawi-v3 value head
as the which decision give `rawi-ensemble` a lower strict DER than
`rawi-v2-int8` on all of `ours-test-sample`.

---

[← Benchmark report](10-benchmark-report.md) · [Home](index.md) · [Install, models and CLI →](12-install-models-cli.md)
