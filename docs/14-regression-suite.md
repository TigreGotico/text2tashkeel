# Score a model on a regression set

<!-- agent-hint:
covers: the regression scorer, the listed sets, the metrics, the JSON keys
source: benchmarks/suite.py, benchmarks/sets.py
generated: no
verify: pytest -q tests
see: 10-benchmark-report.md
note: benchmarks/suite.py holds the scorer; tests/test_suite_scorer.py holds hand-computed counts for each rule on this page. A set is a regression set: record for each model if its training data holds the set.
-->

`benchmarks/suite.py` scores models on sets of vowelled sentences and writes one JSON file for each set and model. Each model gets the same input and the same rules, so the files compare.

## Score a model

1. Put the set in a text file, one vowelled sentence on each line.
2. Run the scorer. `--set` takes a name and the file. `--set` and `--model` each take one or more values, and the scorer writes one file for each pair.

   ```bash
   python benchmarks/suite.py run --set news=news.txt --model rawi-ensemble --out results/
   ```

   ```text
   results/news__rawi-ensemble__1.1.0a2__3f9c2a10.json: 1000 sentences, 49234 letters, der 2.45%, ...
   ```

3. Compare two files of the same set:

   ```bash
   python benchmarks/suite.py compare results/a.json results/b.json
   ```

`--set all` gives each listed set, and `--model all` gives each registry name. Without `--limit`, `catt-ed-int8` scores the first 100 sentences of each set (`DEFAULT_LIMIT`), because it takes about 1 s for one sentence. `--limit 0` scores all sentences.

The file name ends with a digest of the model files, so two revisions of one model do not write the same file.

The scorer removes each combining mark from the sentence, Quranic signs included, and gives the bare text to the model. The run sets `TT_ORT_THREADS=1`, so each ONNX model has one onnxruntime thread. `Diacritizer(threads=1)` gives the same session settings and also runs the graph in sequence. On Linux the main thread also stays on one CPU. With `--limit N` the file name has `__firstN` after the set name.

## The listed sets

`--set` also takes the name of a set from `benchmarks/sets.py`, with no file. The scorer downloads the set from its source at a pinned commit or address, checks the sha256 (for the Tanzil file, the sha256 of the verses, because its notice carries the year of the download), and keeps the file in the text2tashkeel cache. Only the ClArTTS test text is in the repository (`benchmarks/data/`, with its notice), because its licence permits a copy.

| Name | Source | Sentences | Licence | In the rawi training corpus |
| :--- | :--- | ---: | :--- | :--- |
| `catt-gt` | CATT benchmark, `abjadai/catt` | 742 | Apache-2.0 | no |
| `wikinews-2024` | WikiNews 2024, `qcri/advancing-arabic-diacritization` (Mohamed & Mubarak 2025), first reference of each word | 356 | none stated; the articles are from Wikinews, CC BY-SA 4.0 | no |
| `wikinews-2024-any-reference` | the same file, each reference of a word is correct | 356 | the same | no |
| `quran-simple` | Tanzil Project, Simple text 1.1, tanzil.net | 6,236 | CC BY 3.0; the text must not change | no |
| `wikinews-2014` | WikiNews 2014, the same QCRI repository (Darwish et al. 2017) | 393 | none stated; the articles are from Wikinews, CC BY-SA 4.0 | partly |
| `wikinews-2014-clean` | the 274 sentences of `wikinews-2014` that share no 10-word window with the rawi training text | 274 | the same | no |
| `clartts-test` | ClArTTS test transcripts, MBZUAI (Kulkarni et al. 2023) | 205 | CC BY 4.0 | partly |
| `clartts-test-clean` | the 66 sentences of `clartts-test` with no shared 10-word window | 66 | CC BY 4.0 | no |
| `ours-test-sample` | each 80th line of the test split of `TigreGotico/arabic_diacritized_text` | 10,257 | see the dataset card | yes |

WikiNews 2024 has 356 sentence lines. Its references are for each word, not for each sentence. `benchmarks/data/clean-ids.json` holds the line numbers of the two clean subsets.

```bash
python benchmarks/suite.py run --set catt-gt --model rawi-ensemble --out results/
```

The JSON file records the address, the licence and the training note of the set. A set in the training corpus of a model measures memory, not quality: read each score with that note.

In a set with more than one reference, a gold word is `form/form/...`. The model gets the first form without marks. The totals come from the first form, and the errors from the form with the fewest errors.

## How a letter is scored

- Only Arabic letters in U+0600 to U+06FF count. Digits, Latin text, punctuation and presentation forms do not.
- The marks are fathatan, dammatan, kasratan, fatha, damma, kasra, shadda and sukun. A letter is correct when its marks equal the gold marks. The order of shadda and vowel does not matter.
- A gold letter with no mark is correct only when the model gives it no mark.
- The dagger alef is not a mark here. `gold_dagger`, `pred_dagger` and `dagger_hit` count it.
- The forms of alef with hamza or madda are the same letter as the bare alef, and waw and ya with hamza are the same as waw and ya. A model that adds, removes or changes a hamza makes no error. `letter_changed` counts these letters.
- When the model returns other letters or other word limits than the gold sentence has, each letter and word of the sentence is an error in each metric, and `misaligned` counts the sentence. The line that `run` prints gives this count and its share.
- When the model raises an exception, each letter and word of the sentence is an error, and `crashed` counts the sentence.

## The metrics

| Key | Meaning | Case ending | No-mark letters |
| :--- | :--- | :--- | :--- |
| `der` | Letters with wrong marks, divided by all letters. | in | in |
| `der_sukun_free` | `der` where a sukun and no mark are the same. Sets differ in where they write the sukun. | in | in |
| `der_no_case_ending` | `der` without the last letter of each word. | out | in |
| `der_marked` | `der` on the letters that have a gold mark. Use it when the set is only partly vowelled. | in | out |
| `der_aligned` | `der` on the sentences that are not `misaligned` or `crashed`. `der` includes them, so the two values show how much of the error comes from changed text. It has no interval, and it is `null` when no sentence is aligned. | in | in |
| `wer` | Words with one or more wrong letters, divided by all words. | in | in |
| `wer_no_case_ending` | `wer` without the last letter of each word. | out | in |

The two last columns name the scoring variant, as in Fadel et al. 2019 ("Arabic Text Diacritization Using Deep Neural Networks") and Alasmary et al. 2024 ("CATT: Character-based Arabic Tashkeel Transformer"). "Case ending" is `in` when the last letter of each word counts. "No-mark letters" is `in` when a letter with no mark in the reference counts. The `variants` key of each file holds the same values, with `sukun_equals_no_mark` for `der_sukun_free`.

Each metric has a `value` and a `ci95`: the 2.5 and 97.5 percentiles of 1,000 bootstrap draws over sentences, with seed 0.

## The JSON file

| Key | Content |
| :--- | :--- |
| `set` | Name, `url` (the address of a listed set, or the file name), sha256 of the file, the number of sentences scored (`sentences`), and `sentences_sha256`, the sha256 of the scored sentences joined with newlines. A listed set also has `licence` and `in_rawi_training`. |
| `model` | Name, and each model file with its size and sha256. |
| `text2tashkeel` | The package version. |
| `counts` | The totals of each column. |
| `variants` | For each metric, `case_ending`, `no_mark_class` and `sukun_equals_no_mark`. |
| `speed` | The box label from the environment variable `BENCH_BOX` (else the host name) and the CPU model, `onnxruntime_threads`, the number of threads in the process (`process_threads`), then the median and 90th percentile of the time for one sentence in milliseconds, and letters for each second. |
| `confusion` | For each letter of an aligned sentence, one count under `gold marks > predicted marks`, for example `none > sukun`. `all` holds each letter. `alef_before_lam` holds the bare alef at the start of a word before a lam, where sets differ on the fatha of the article. |
| `columns`, `sentences` | The counts of each sentence, for a paired comparison. |

## Print the result table

```bash
python benchmarks/suite.py table --results benchmarks/results/ --format md
```

`table` reads each JSON file in the directory and prints a set × model table of the strict DER and a table of the sukun-free DER, in percent. `--metric der` prints only one table. The header of the last column names the scoring variant. The column `n` gives the number of sentences scored; it is `mixed` when the cells of a row differ, and then each cell gives its own `n`. When the cells differ in text2tashkeel version or box, each cell gets a number, and a list under the tables gives the version and box of each number. Otherwise one line gives them. `--format tsv` prints one line for each cell, with the version and the box.

The tables of [Models and benchmarks](08-models-and-benchmarks.md) and of the [benchmark report](10-benchmark-report.md) are this output. `tests/test_docs.py` compares each table after a `<!-- results: suite.py table ... -->` marker with the output of `table` for the arguments in the marker. After a change to a result file, write the new output into each table.

## Run the full grid on one CPU

This command scores each registry name on each listed set, with one thread, at the lowest priority:

```bash
OMP_NUM_THREADS=1 BENCH_BOX=laptop CAP_TIME=86400 nice -n 19 ~/AgentWorkspaces/tools/cap python benchmarks/suite.py run --set all --model all --out benchmarks/results/
```

The scorer sets one onnxruntime thread for each model and keeps the main thread on one CPU. `catt-ed-int8` scores the first 100 sentences of each set.

`compare` gives, for each metric, the difference of the second file from the first with a paired bootstrap interval. It also gives an exact McNemar test on the sentences that only one of the two models got fully correct.

---

[← Run rawi-ensemble in loom](13-loom-export.md) · [Home](index.md) · [For agents →](agents.md)
