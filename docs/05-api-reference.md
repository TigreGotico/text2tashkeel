# 5. API reference

<!-- agent-hint:
covers: every public name of text2tashkeel (__all__), the Diacritizer flags, logits and decode, register_model arch values, the CLI flags
source: text2tashkeel/__init__.py, text2tashkeel/orthography.py, text2tashkeel/_registry.py, text2tashkeel/waqf.py, text2tashkeel/__main__.py
generated: no; the `# 'value'` comments of the python blocks run in tests/test_docs.py
verify: python -c 'import re, text2tashkeel as tt; from text2tashkeel.__main__ import main; import subprocess, sys; t=open("docs/05-api-reference.md", encoding="utf-8").read().split("\n-" + "->\n", 1)[1]; miss=[n for n in tt.__all__ if n != "__version__" and not re.search(r"\b%s\b" % n, t)]; assert not miss, miss; assert all(hasattr(tt, n) for n in re.findall(r"^## `(\w+)", t, re.M)) and all(hasattr(tt.Diacritizer, n) for n in re.findall(r"^### `\.(\w+)", t, re.M)); h=subprocess.run([sys.executable, "-m", "text2tashkeel", "--help"], capture_output=True, text=True).stdout; f=lambda s: set(re.findall(r"(?<![\w-])--[a-z]+", s)); assert f(t.split("\n## CLI",1)[1]) == f(h), f(h)' && pytest -q tests/test_docs.py
see: 04-inference-pipeline.md, 08-models-and-benchmarks.md, 12-install-models-cli.md
-->

The public names are the names in `text2tashkeel.__all__`: `Diacritizer`, `diacritize`, `available_models`, `register_model`, `is_cached`, `Text2TashkeelError`, `ModelDownloadError`, `ModelLoadError`, `pausal`, `ORTHOGRAPHIC_MARKS`, `source_marks`, `allowed_classes`, `pinned_class`, `project_class`, `DEFAULT_MODEL`, `BUNDLED`, `EXTERNAL`, `UNCONSTRAINED` and `__version__`. A module with a leading underscore (`text2tashkeel._registry` and the others) is private and can change.

## Model names

```python
from text2tashkeel import available_models, DEFAULT_MODEL, BUNDLED, EXTERNAL, UNCONSTRAINED
DEFAULT_MODEL                         # 'rawi-ensemble'
len(available_models())               # 11
available_models(bundled_only=True)   # ['rawi-ensemble', 'rawi-v2-int8', 'rawi-v3-int8']
sorted(EXTERNAL)                      # ['barq', 'rawi-fasih']
sorted(UNCONSTRAINED)                 # ['barq', 'bilstm', 'catt-ed-int8', 'catt-int8', 'libtashkeel', 'shakkala-int8']
```

- `available_models(bundled_only=False) -> list[str]` gives the 11 names: `rawi-ensemble`, `rawi-v2`, `rawi-v2-int8`, `rawi-v3-int8`, `bilstm`, `libtashkeel`, `shakkala-int8`, `catt-int8`, `catt-ed-int8`, `rawi-fasih`, `barq`. With `bundled_only=True`, it gives only the names in `BUNDLED`.
- `BUNDLED`: the names whose files are in the wheel. These names work offline.
- `EXTERNAL`: the GPL-3.0 names that download from their GitHub repositories on first use, with no extra package. See [Third-party models](12-install-models-cli.md#third-party-models).
- `UNCONSTRAINED`: the names with no constraint decoder. These models can change a letter of the input.
- Each other name downloads its files from Hugging Face on first use. This needs the `hf` extra (`pip install "text2tashkeel[hf]"`). With no extra, the call raises `ModelDownloadError`, and its message names the extra.

[Models and benchmarks](08-models-and-benchmarks.md) tells what each model is.

## `Diacritizer`

```python
Diacritizer(model="rawi-ensemble", providers=None, threads=None, waqf=False,
            preserve_orthography=None, respect_existing=None, allow_restoration=None)
```

| Parameter | Default | Effect |
| :--- | :--- | :--- |
| `model` | `DEFAULT_MODEL` | A name from `available_models()`. An other name raises `ValueError`. |
| `providers` | `None` (CPU) | onnxruntime execution providers, for example `["CUDAExecutionProvider", "CPUExecutionProvider"]`. |
| `threads` | `None` | onnxruntime intra- and inter-op threads. A positive int; `0` or less raises `ValueError`. With one intra-op thread, `threads=1` gives the same output on every run and on every machine thread count. `None` uses `TT_ORT_THREADS` when it is set, else the onnxruntime default. |
| `waqf` | `False` | Drop the case and mood endings with `pausal`, which gives the spoken pausal form. |
| `preserve_orthography` | `None` (on) | The model cannot change a letter that the input spells, for example `آ` to `أ`. |
| `respect_existing` | `None` (on) | The model keeps each mark that the input has. |
| `allow_restoration` | `None` (off) | The model can add a hamza to a letter that has none, for example `أ` for a bare `ا`. With `preserve_orthography=False`, `True` raises `ValueError`. |

The three constraint flags apply to `rawi-ensemble`, `rawi-v2`, `rawi-v2-int8`, `rawi-v3-int8` and `rawi-fasih`. `None` gives the default. A constraint flag that is not `None` on a name in `UNCONSTRAINED` raises `ValueError` at once. With the default flags, the output with each Arabic mark removed is equal to the input with each Arabic mark removed.

The onnxruntime session loads on the first call. A constraint flag that is not `None` loads it in the constructor. `Diacritizer` objects of one model, one `providers` value and one `threads` value share one session, with or without constraint flags.

```python
from text2tashkeel import Diacritizer
Diacritizer().diacritize("اكرم محمد ابراهيم")                          # 'اَكْرَمَ مُحَمَّدٌ ابْرَاهِيمَ'
Diacritizer(allow_restoration=True).diacritize("اكرم محمد ابراهيم")  # 'أَكْرَمَ مُحَمَّدٌ إبْرَاهِيمَ'
```

### `.diacritize(text: str) -> str`

Returns *text* with the predicted marks, NFC-normalized. With `waqf=True`, it applies `pausal` to the result. `d(text)` is the same call. Give one sentence for each call: [Inference pipeline](04-inference-pipeline.md#43-batching-read-this-before-you-try-to-speed-it-up) tells why.

### `.logits(text: str)`

Returns `(bare, logits, classes)`:

- `bare`: the NFD form of *text* without its combining marks (Unicode category Mn). Each character of `bare` gets one row of `logits`.
- `logits`: a float32 `[len(bare), 75]` array before the constraints, or `None` when `bare` is empty.
- `classes`: the label of each class, in id order. `classes[0]` is `""`, no mark.

`rawi-ensemble`, `rawi-v3-int8`, `rawi-v2` and `rawi-v2-int8` support it. An other model raises `NotImplementedError`. `rawi-fasih` raises `NotImplementedError` too: its ONNX file has no `gated_logits` output.

For `rawi-ensemble` and `rawi-v3-int8`, the rows are the value-head logits with the gate in class 0. Where the gate puts no mark, class 0 is `v0 + relu(max - v0 + 1)`, so the argmax of the row is class 0. The other classes keep their scores; the rows are not normalized. [Inference pipeline](04-inference-pipeline.md#the-gate-in-the-logits) gives the gate of each model.

The masked argmax gives the class of each character:

1. A character that is not a letter (category L*) gets class 0.
2. When the source marks of the character have a mark that is not in `ORTHOGRAPHIC_MARKS`, and `pinned_class(classes, marks)` is not `-1`, the class is that pinned class.
3. Else the argmax over `allowed_classes(classes, marks, allow_restoration, letter)`. A letter in `text2tashkeel.orthography.ALIFS` (ا, ٱ) with no orthographic mark takes no class with a shadda (U+0651) and no orthographic mark: an alif never geminates (Sibawayh, *al-Kitāb*, ed. Hārūn, vol. 4, the idghām chapter: «لأن الألف لا تدغم في الألف»; Ibn Jinnī, *Sirr ṣināʿat al-iʿrāb*, vol. 2: «لأن الألف لا تدغم أبدا»), and a shadda is the written mark of a geminate (Wright, *A Grammar of the Arabic Language*, vol. I, §11 Rem. b). An alif with a hamza is a consonant and can take a shadda, as in سَأَّالٌ (Wright, vol. I, §11 Rem. c). On a letter with no orthographic mark (`allow_restoration` false), each class with an orthographic mark gives its logit to the class with the same other marks and none first: that class takes the maximum of the two logits (`hamza_folds`). The hamza or madda is spelling that the input does not have, so the vowel of the model stays. On a tie, the lowest id wins. An empty list gives class 0.

The marks are the set of Mn code points on the same character after NFD (`source_marks`). The mask reads nothing else. A consumer removes the marks by category Mn with its own Unicode tables. The sidecar lists the Mn ranges of one Unicode version for information only. The Arabic marks that the model labels (U+064B to U+0655, U+0670) are Mn in each Unicode version. With the default flags, `.decode(bare, masked argmax)` is equal to `.diacritize(text)` for `rawi-ensemble`, `rawi-v3-int8`, `rawi-v2` and `rawi-v2-int8`. `rawi-fasih` has no `gated_logits`, so its `.diacritize` applies `project_class` to the `gated_cls` decision.

`text2tashkeel/models/rawi_ensemble.int8.contract.json` is in the wheel next to the stitched file. It holds the SHA-256 of the file, the Hugging Face repositories and revisions of the members and their PyTorch checkpoints, the tensor names, types and shapes, the character vocabulary with the unknown id, the code points that NFD removal deletes, the label and the written marks of each class, and the `allowed_classes` and `pinned_class` tables, and the `no_shadda_letters`. `tests/data/logits_golden.json` gives the argmax of 201 inputs with no mask and with each mask mode. `tools/build_ensemble_v2v3_onnx.py --sidecar` writes the JSON; `tools/build_logits_golden.py` writes the golden file.

### `.decode(bare: str, classes_per_char) -> str`

Puts one class id on each letter of *bare* and returns the NFC text. It writes the Arabic marks of each class, as `.diacritize` does. The same models support it.

```python
d = Diacritizer("rawi-v2-int8")
bare, logits, classes = d.logits("كتب")
logits.shape                              # (3, 75)
d.decode(bare, logits.argmax(-1))         # 'كَتَبَ'
```

## `diacritize(text, model="rawi-ensemble", waqf=False) -> str`

The same as `Diacritizer(model).diacritize(text)`, with one shared `Diacritizer` for each model name. Use it in short scripts. A service that needs `providers` or a constraint flag makes its own `Diacritizer`.

## `pausal(text, phrase_final_only=False) -> str`

Removes the final short vowel or tanwīn of each Arabic word of vowelled *text*, which gives the pausal (waqf) form. Words with a fixed ending, for example هُوَ and ذَلِكَ, also lose the final short vowel. Tanwīn fatḥ becomes a long ā: the fatḥa stays, and when no alif follows the mark, for example after a final hamza (سَمَاءً), the function writes an alif (سَمَاءَا). The function writes no sukūn in place of the vowel. Latin letters, digits, punctuation and white space do not change. With `phrase_final_only=True`, only the last word before punctuation or the end of the text changes.

```python
from text2tashkeel import pausal
pausal("ذَهَبَ الوَلَدُ إِلَى المَدْرَسَةِ")                           # 'ذَهَب الوَلَد إِلَى المَدْرَسَة'
pausal("ذَهَبَ الوَلَدُ إِلَى المَدْرَسَةِ", phrase_final_only=True)   # 'ذَهَبَ الوَلَدُ إِلَى المَدْرَسَة'
```

## Orthography constraints

These names restrict the class that a letter takes to the marks that the input already spells. A class is an id into the `classes` list that [`.logits()`](#logitstext-str) returns; each entry is the diacritic string of that class. *Source marks* are the marks that the input carries on one base character. Mask `logits` with `allowed_classes`, or pin a letter with `pinned_class`, before the argmax, then call [`.decode()`](#decodebare-str-classes_per_char---str).

- `ORTHOGRAPHIC_MARKS`: a `frozenset` of the three marks that are part of the spelling: hamza above, hamza below and madda. A class that drops or swaps one of them changes the word.
- `source_marks(text, normalize) -> (bases, marks)`: splits *text* with the function *normalize* (the NFD of the model) into the base characters and, for each one, the set of marks on it. The two index-align with the rows of `logits`.
- `allowed_classes(classes, marks_here, allow_restoration=False, letter="") -> list[int]`: the ids that a letter with the source marks *marks_here* may take. A letter with an orthographic mark takes only the classes with exactly that set; a madda takes only the class with the madda alone. A letter with none takes the classes with none, or every class when `allow_restoration` is true. When *letter* is in `ALIFS` and *marks_here* has no orthographic mark, no class with a shadda and no orthographic mark is allowed.
- `pinned_class(classes, marks_here) -> int`: the id of the shortest class that spells the set *marks_here* exactly, or `-1` when no class does. Use it where the input has vowel marks already.
- `project_class(classes, predicted, marks_here, allow_restoration=False) -> int`: for a model that gives one class id and no logits. It keeps the vowel marks of class *predicted* and replaces its orthographic marks with the source marks. When no class spells the result, it takes the nearest allowed class.

`text2tashkeel.orthography.hamza_folds(classes) -> list[tuple[int, int]]`, outside the package root, gives the pairs (class with an orthographic mark, class with the same other marks and none). The masked argmax uses them on a letter with no orthographic mark.

```python
import unicodedata
from text2tashkeel import ORTHOGRAPHIC_MARKS, allowed_classes, pinned_class, project_class, source_marks
classes = ["", "\u064e", "\u0654", "\u0654\u064e", "\u0653"]   # no mark, fatha, hamza, hamza + fatha, madda
nfd = lambda t: unicodedata.normalize("NFD", t)
bases, marks = source_marks("\u0623\u0628", nfd)
bases                                                          # '\u0627\u0628'
sorted(m == "\u0654" for m in marks[0])                         # [True]
len(ORTHOGRAPHIC_MARKS)                                        # 3
allowed_classes(classes, marks[0])                             # [2, 3]
allowed_classes(classes, marks[1])                             # [0, 1]
allowed_classes(classes, marks[1], allow_restoration=True)     # [0, 1, 2, 3, 4]
pinned_class(classes, {"\u064e"})                              # 1
pinned_class(classes, {"\u064f"})                              # -1
project_class(classes, 1, marks[0])                            # 3
```

## `register_model(name, onnx_path, vocab_path=None, *, arch="rawi", threshold=0.5)`

Makes `Diacritizer(name)` load your own ONNX file. A name that exists already gets the new model.

| `arch` | `onnx_path` | `vocab_path` |
| :--- | :--- | :--- |
| `rawi` | single-head rawi model | vocab JSON with `char_to_idx` and `diac_to_idx` |
| `two-head` | presence and value heads; `threshold` is the presence threshold | the same vocab JSON |
| `stitched` | one graph with a gate and a value model, as `rawi-ensemble` | the same vocab JSON |
| `bilstm` | BiLSTM with attention | none |
| `libtashkeel` | libtashkeel model | maps JSON |
| `catt` | CATT encoder-only model | none |
| `catt-ed` | CATT encoder | CATT decoder ONNX |
| `shakkala` | Shakkala model | a directory with `input_vocab_to_int.json` and `output_int_to_vocab.json` |

An other `arch` value raises `ValueError`.

```python
from text2tashkeel import register_model, Diacritizer
register_model("my-rawi", "my_model.onnx", "my_vocab.json", arch="rawi")
Diacritizer("my-rawi").diacritize("نص عربي")
```

## `is_cached(model) -> bool`

Gives `True` when each file of the model is on disk: in the wheel, in the Hugging Face cache, or in `~/.cache/text2tashkeel/`. It makes no network request. A name in `BUNDLED` always gives `True`.

## Errors

`text2tashkeel.errors` holds the exceptions. The package exports each one.

| Exception | Raised when |
| :--- | :--- |
| `Text2TashkeelError` | The base class of the two exceptions below. |
| `ModelDownloadError` | A file is not on disk and its download failed: no network, no `hf` extra, or a wrong sha256. A file that ships in the wheel and is missing from the install raises it with no request: reinstall the package. |
| `ModelLoadError` | The files are on disk, but they did not load, for example a corrupt ONNX file. |

The message names the model. `__cause__` holds the network or file error. The model loads at the first `.diacritize` or `.logits` call, so the exception comes from that call.

A model with its files on disk loads offline and makes no network request. A model with no files on disk and no network raises `ModelDownloadError` after one request of `HF_HUB_ETAG_TIMEOUT` seconds (default 10).

## CLI

The `text2tashkeel` command and `python -m text2tashkeel` are the same.

| Flag | Effect |
| :--- | :--- |
| `text ...` | The text to diacritize. With no text, the command reads standard input, one line at a time; an empty line stays empty. |
| `-m`, `--model` | A name from `available_models()`. Default `rawi-ensemble`. |
| `-w`, `--waqf` | Drop the case and mood endings (pausal form). |
| `-h`, `--help` | Show the flags. |

```bash
text2tashkeel "كتب محمد"
echo "كتب محمد" | text2tashkeel -m rawi-v2-int8 --waqf
```

---

[← Inference pipeline](04-inference-pipeline.md) · [Home](index.md) · [Glossary →](06-glossary.md)
