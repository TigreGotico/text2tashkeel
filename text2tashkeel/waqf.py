"""Waqf (pausal form): drop the final short vowel and tanwīn a diacritizer restores.

At a pause, a word ends without its final short vowel (Ghalāyīnī, جامع الدروس
العربية, vol. 2 p. 126; Wright, *A Grammar of the Arabic Language*, 3rd ed.,
vol. II §§223–230). The rule has no lexical exceptions: fixed-ending (mabnī)
words such as هُوَ, ذَلِكَ, قَبْلُ lose the vowel too (Ghalāyīnī vol. 2 pp. 133–134;
Wright II §230 Rem. b). The dropped vowel is not replaced by a written sukūn.
The optional hāʾ al-sakt (هُوَهْ) is a variant and is not produced (Ibn ʿAqīl,
شرح ألفية, vol. 2 p. 518).

    >>> pausal("كِتَابٌ جَمِيلٌ")
    'كِتَاب جَمِيل'
"""

from __future__ import annotations

import re

__all__ = ["pausal"]

FATHA = "َ"
DAMMA = "ُ"
KASRA = "ِ"
SUKUN = "ْ"
SHADDA = "ّ"
TANWIN_FATH = "ً"
TANWIN_DAMM = "ٌ"
TANWIN_KASR = "ٍ"

#: The short vowels that a pause deletes word-finally (the case/mood endings).
SHORT_VOWELS = (FATHA, DAMMA, KASRA)

#: The tanwīn that a pause deletes outright, /n/ and all.
DROPPED_TANWIN = (TANWIN_DAMM, TANWIN_KASR)

#: Marks that survive a pause untouched.
KEPT = (SUKUN, SHADDA)

#: A word is the maximal run of Arabic letters and marks.
_WORD = re.compile(r"[ء-ٰٟٱ-ۓ]+")

#: Trailing marks: the diacritics sitting at the very end of a word.
_TRAILING_MARKS = re.compile(r"[ً-ْٰ]+$")


def _fatha_on_last_consonant(stem: str) -> str:
    """Give the last letter of *stem* a fatḥa, keeping its shadda.

    The fatḥa goes before the shadda, the canonical (NFC) order, which is the
    order the other spelling (حَقًّا → حَقَّا) already gives.
    """
    marks = _TRAILING_MARKS.search(stem)
    if not marks:
        return stem + FATHA
    kept = SHADDA if SHADDA in marks.group() else ""
    return stem[: marks.start()] + FATHA + kept


def _pausal_word(word: str) -> str:
    """Apply the pausal rules to one word.

    Works on the *set* of trailing marks rather than the last character: a
    geminate ending is written both ways in the wild — C + shadda + harakah and
    C + harakah + shadda — and only one of those puts the vowel last.
    """
    # Tanwīn al-fatḥ lengthens rather than vanishing: the carrying alif is
    # already written, so the mark degrades to a plain fatḥa (kitāban →
    # kitābā). It is handled first and by a whole-word search, because it sits
    # *before* the alif and so is not among the word's trailing marks at all.
    # Tanwīn only ever occurs word-finally, so this cannot fire mid-word.
    if TANWIN_FATH in word:
        # Tāʾ marbūṭa drops tanwīn fatḥ too: Wright II §226, p. 369.
        if word.endswith("ة" + TANWIN_FATH):
            return word[:-1]
        # The tanwīn is often written on the carrier itself (كِتَاباً, هُدىً)
        # rather than on the consonant before it (كِتَابًا, هُدًى). Both
        # spellings have one pausal form: the fatḥa belongs to the consonant
        # and the carrier stays as the long ā (كِتَابَا, هُدَى).
        if len(word) > 2 and word[-2:] in ("ا" + TANWIN_FATH, "ى" + TANWIN_FATH):
            return _fatha_on_last_consonant(word[:-2]) + word[-2]
        # Tanwīn fatḥ becomes a long ā: Ghalāyīnī vol. 2 p. 126. With no
        # carrier alif (سَمَاءً), the alif is written so the ā is read.
        if word.endswith(TANWIN_FATH):
            return word[:-1] + FATHA + "ا"
        return word.replace(TANWIN_FATH, FATHA)

    marks = _TRAILING_MARKS.search(word)
    if not marks:
        return word  # ends in a bare letter or a long vowel — nothing to drop

    tail = marks.group()
    stem = word[: marks.start()]

    # The other two tanwīn go entirely, along with their /n/; and a final short
    # vowel is the case or mood ending, so it goes too. Either way the marks
    # that survive a pause — shadda's gemination, a sukūn — are kept, in the
    # order they were written: ḥaqqun → ḥaqq keeps its gemination.
    # Tanwīn ḍamm and kasr drop (Ghalāyīnī vol. 2 p. 126); every final short
    # vowel drops, mabnī words included (Ghalāyīnī vol. 2 pp. 126, 133, 134;
    # Wright II §230 Rem. b, p. 373).
    if any(t in tail for t in DROPPED_TANWIN) or any(v in tail for v in SHORT_VOWELS):
        return stem + "".join(ch for ch in tail if ch in KEPT)

    return word


#: A phrase ends at sentence punctuation or at the end of the string.
_PHRASE = re.compile(r"[^.!?،؛؟…\n]+|[.!?،؛؟…\n]+")

#: Sentence punctuation, Arabic and Latin.
_PUNCT = frozenset(".!?،؛؟…\n")


def pausal(text: str, phrase_final_only: bool = False) -> str:
    """Rewrite fully-diacritized *text* into its pausal (waqf) form.

    Drops the word-final case and mood endings a diacritizer restores, so the
    text reads the way it is *spoken* rather than the way it is parsed.
    Anything that is not an Arabic word — Latin, digits, punctuation,
    whitespace — passes through untouched.

    Args:
        phrase_final_only: apply the pause only where a pause actually falls —
            at the end of a phrase — which is *literal* waqf: mid-phrase words
            keep their endings and are read in connected form (waṣl). This is
            the classical recitation register.

            The default (``False``) drops the endings **throughout**, which is
            what the spoken language does: the modern dialects have no iʿrāb at
            all, and a leveled register reads a whole sentence without case
            endings, not just its last word. That — not classical waqf — is the
            register a TTS voice should speak, so it is the default.
    """
    if not phrase_final_only:
        return _WORD.sub(lambda m: _pausal_word(m.group()), text)

    out = []
    for chunk in _PHRASE.findall(text):
        if chunk and chunk[0] in _PUNCT:
            out.append(chunk)
            continue
        # Only the last Arabic word of the phrase stands at the pause.
        words = list(_WORD.finditer(chunk))
        if not words:
            out.append(chunk)
            continue
        last = words[-1]
        out.append(
            chunk[: last.start()]
            + _pausal_word(last.group())
            + chunk[last.end():]
        )
    return "".join(out)
