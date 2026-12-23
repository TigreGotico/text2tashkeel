"""What the writing already decided, and what it left to the model.

The rawi models normalize to NFD, so a hamza or a madda is a mark on a bare
alif, and 29 of their classes carry one. A model can so change a letter (⟨آ⟩ to
⟨أ⟩) or overwrite a mark that a human wrote. The constraints remove the classes
that contradict the input before the argmax, so the model cannot choose them.

* :data:`ORTHOGRAPHIC_MARKS` (hamza above, hamza below, madda) are written; a
  class that drops or swaps one is removed.
* :data:`VOCALIC_MARKS` (ḥarakāt, shadda, tanwīn, dagger alef) are what the
  reader supplies; the model chooses them.

Where the input letter has no mark, the model may add a hamza only when
restoration is allowed.
"""

from __future__ import annotations

import unicodedata
from typing import List, Sequence, Set, Tuple

__all__ = [
    "ORTHOGRAPHIC_MARKS",
    "VOCALIC_MARKS",
    "source_marks",
    "allowed_classes",
    "pinned_class",
    "project_class",
    "MADDA",
    "ALIFS",
    "hamza_folds",
]

#: Marks that are part of the SPELLING: written, never omitted, never restored.
#: A model that changes one of these has changed the word, not marked it.
ORTHOGRAPHIC_MARKS = frozenset({
    "ٔ",  # hamza above  — أ = ا + this, ئ = ي + this
    "ٕ",  # hamza below  — إ
    "ٓ",  # madda above  — آ
})

#: The madda ⟨آ⟩ is vowel-complete: it already *is* /ʔaː/, so the letter carrying
#: it takes no ḥaraka of its own. A class that puts a fatḥa on a madda alif is not
#: a possible reading of Arabic, so it is not offered — otherwise projecting a
#: predicted "hamza + fatḥa" onto a madda would yield ⟨آَ⟩, which nobody writes.
MADDA = "ٓ"

#: An alif never geminates, and shadda marks a geminate. Sibawayh, al-Kitāb (ed. Hārūn) IV, idghām:
#: «لأن الألف لا تدغم في الألف»; Ibn Jinnī, Sirr ṣināʿat al-iʿrāb II: «لأن الألف لا تدغم أبدا»;
#: Wright, Grammar I §11 Rem. b. A hamza alif geminates (Rem. c: سَأَّالٌ), so the rule skips it.
ALIFS = frozenset({"ا", "ٱ"})
SHADDA = "ّ"

#: Marks the writing OMITS: what the reader supplies, and what a diacritizer is for.
VOCALIC_MARKS = frozenset({
    "ً", "ٌ", "ٍ",  # tanwīn: fatḥatān, ḍammatān, kasratān
    "َ", "ُ", "ِ",  # fatḥa, ḍamma, kasra
    "ّ",                      # shadda
    "ْ",                      # sukūn
    "ٰ",                      # dagger alef
})


def _orthographic(marks: Sequence[str]) -> Set[str]:
    return {m for m in marks if m in ORTHOGRAPHIC_MARKS}


def source_marks(text: str, normalize) -> Tuple[str, List[Set[str]]]:
    """``(bases, marks)``: the base characters of *text* and, for each, the set of marks on it.

    *normalize* is the backend's own normalizer, so the decomposition here is the
    same one the model sees and the two index-align — which is the only reason a
    mask built from the source can be applied to the model's output at all.
    """
    bases: List[str] = []
    marks: List[Set[str]] = []
    for ch in normalize(text):
        if unicodedata.category(ch) == "Mn":
            if marks:
                marks[-1].add(ch)
        else:
            bases.append(ch)
            marks.append(set())
    return "".join(bases), marks


def allowed_classes(
    classes: Sequence[str],
    marks_here: Set[str],
    allow_restoration: bool = False,
    letter: str = "",
) -> List[int]:
    """The ids in *classes* (the ``classes`` of ``Diacritizer.logits``) that a letter with *marks_here* may take.

    * The source spells an orthographic mark → only classes carrying **exactly**
      that set. The model may still choose any vowel it likes on top.
    * The source carries none → the model is free, and may restore one
      (``allow_restoration``), because a defectively-spelled alif is a real thing
      these models are built to fix.
    * A *letter* in :data:`ALIFS` with no orthographic mark takes no class with a
      shadda and no orthographic mark.
    """
    here = _orthographic(marks_here)
    if MADDA in here:
        # A madda alif is already /ʔaː/. It takes no ḥaraka, so exactly one class
        # is possible and the model is not asked.
        return [i for i, c in enumerate(classes) if set(c) == {MADDA}]
    if here:
        allowed = [i for i, c in enumerate(classes) if _orthographic(c) == here]
    elif allow_restoration:
        allowed = list(range(len(classes)))
    else:
        allowed = [i for i, c in enumerate(classes) if not _orthographic(c)]
    if letter in ALIFS and not here:
        return [i for i in allowed if SHADDA not in classes[i] or _orthographic(classes[i])]
    return allowed


def hamza_folds(classes: Sequence[str]) -> List[Tuple[int, int]]:
    """``(class, plain class)`` pairs: a class with an orthographic mark (hamza or
    madda), and the class with the same other marks and none.

    On a letter with no orthographic mark and restoration off, the mask removes the
    first class, and the plain class takes ``max(own logit, class logit)``: the
    model's vowel stays.
    """
    folds = []
    for i, c in enumerate(classes):
        if ORTHOGRAPHIC_MARKS & set(c):
            plain = pinned_class(classes, set(c) - ORTHOGRAPHIC_MARKS)
            if plain >= 0:
                folds.append((i, plain))
    return folds


def pinned_class(classes: Sequence[str], marks_here: Set[str]) -> int:
    """The id in *classes* that spells the mark set *marks_here* exactly, or ``-1`` if none does.

    Used where the source already carries vocalic marks: a human's tashkeel is
    the answer, not a prediction to be made, so the position is pinned to what is
    written and the model is not consulted.

    The vocabulary contains **duplicate-mark classes** — one of rawi's 73 spells
    kasra + kasra + shadda — which carry the same mark *set* as a well-formed
    class. Matching on the set alone would pin a letter to a class that writes its
    kasra twice, and the result would not even be idempotent. So among the classes
    with the right set, take the shortest: the one that says it once.
    """
    candidates = [i for i, c in enumerate(classes) if set(c) == marks_here]
    if not candidates:
        return -1
    return min(candidates, key=lambda i: len(classes[i]))


def project_class(
    classes: Sequence[str],
    predicted: int,
    marks_here: Set[str],
    allow_restoration: bool = False,
) -> int:
    """The id in *classes* nearest to *predicted* that keeps the vocalic marks and the written orthographic marks *marks_here*.

    For a backend that hands back a **decision** rather than a distribution — the
    stitched ensemble emits one class id per letter, with the gating already
    folded into the graph — there are no logits left to mask. But the decision is
    still a *class*, and a class factors cleanly into two independent parts: the
    orthographic marks (which the writing fixed) and the vocalic ones (which the
    model was actually asked about).

    So keep the model's vocalic answer and swap its orthographic marks for the
    source's. The vowel decision survives intact; only the part it was never
    entitled to decide is overwritten.

    Nearest rule: when no class spells that combination, take the allowed class
    with the fewest marks added or removed, then the shortest, then the lowest id.
    When no class is allowed (a mark set no class spells), keep the prediction.
    """
    here = _orthographic(marks_here)
    predicted_marks = set(classes[predicted])
    predicted_ortho = _orthographic(predicted_marks)
    if MADDA in here:
        want = {MADDA}  # vowel-complete: no ḥaraka rides on a madda alif
    elif predicted_ortho == here:
        return predicted
    elif not here and allow_restoration:
        return predicted  # a silent letter: restoring a hamza is the model's job
    else:
        want = (predicted_marks - predicted_ortho) | here
    projected = pinned_class(classes, want)
    if projected >= 0:
        return projected
    allowed = allowed_classes(classes, marks_here, allow_restoration)
    if not allowed:  # no class spells this mark set, e.g. hamza above and below together
        return predicted
    return min(allowed, key=lambda i: (len(set(classes[i]) ^ want), len(classes[i]), i))
