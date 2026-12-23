"""The pausal (waqf) transform: drop the iʿrāb a diacritizer restores."""
import pytest

from text2tashkeel import Diacritizer, pausal


# ─── the rules ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("marked,spoken,rule", [
    # A final short vowel is the case/mood ending — it goes.
    ("كِتَابٌ", "كِتَاب", "final ḍamma (nominative) dropped"),
    ("فِي الْبَيْتِ", "فِي الْبَيْت", "final kasra (genitive) dropped"),
    ("بَيْتٌ", "بَيْت", "tanwīn ḍamm dropped with its /n/"),
    ("كِتَابٌ جَمِيلٌ", "كِتَاب جَمِيل", "every word, not just the last"),
    # Tanwīn al-fatḥ is the exception: it lengthens rather than vanishing.
    ("كِتَابًا", "كِتَابَا", "tanwīn fatḥ → fatḥa, the alif carries /aː/"),
    ("مَرْحَبًا", "مَرْحَبَا", "tanwīn fatḥ → fatḥa"),
    # Gemination survives — only the vowel riding on the shadda goes.
    ("الْحَقُّ", "الْحَقّ", "shadda kept, ḍamma dropped"),
    ("مُدَرِّسٌ", "مُدَرِّس", "internal shadda untouched"),
    # Tāʾ marbūṭa keeps its preceding vowel, loses its own ending.
    ("مَدْرَسَةٌ", "مَدْرَسَة", "tāʾ marbūṭa ending dropped"),
    # Sukūn and long vowels are not endings.
    ("بِكُمْ", "بِكُمْ", "sukūn is not a case ending"),
    ("فِي", "فِي", "a long vowel is not a case ending"),
])
def test_pausal_rules(marked, spoken, rule):
    assert pausal(marked) == spoken, rule


# Ghalāyīnī vol. 2 p. 126: «فإن كانت الحركةُ فتحةً، ابدلتَ التنوينَ ألفاً».
# Without a written carrier alif, the pausal form writes fatḥa + alif.
@pytest.mark.parametrize("marked,spoken", [
    ("سَمَاءً", "سَمَاءَا"),
    ("مَاءً", "مَاءَا"),
    ("جُزْءًا", "جُزْءَا"),
    ("شَيْئًا", "شَيْئَا"),
    ("هُدًى", "هُدَى"),
    ("مَدْرَسَةً", "مَدْرَسَة"),
])
def test_tanwin_fath_reads_long_a(marked, spoken):
    assert pausal(marked) == spoken


# The tanwīn is just as often typed on the carrier as on the consonant before
# it (Arabic keyboards put it after the alif: جداً، شكراً). Both spellings
# of a word have the same pausal form, with the fatḥa on the consonant.
@pytest.mark.parametrize("on_carrier,on_consonant,spoken", [
    ("كِتَاباً", "كِتَابًا", "كِتَابَا"),
    ("أَيْضاً", "أَيْضًا", "أَيْضَا"),
    ("شَيْئاً", "شَيْئًا", "شَيْئَا"),
    ("جُزْءاً", "جُزْءًا", "جُزْءَا"),
    ("حَقّاً", "حَقًّا", "حَقَّا"),
    ("هُدىً", "هُدًى", "هُدَى"),
    ("فَتىً", "فَتًى", "فَتَى"),
    ("مُسْتَشْفىً", "مُسْتَشْفًى", "مُسْتَشْفَى"),
])
def test_tanwin_fath_on_the_carrier(on_carrier, on_consonant, spoken):
    assert pausal(on_carrier) == spoken
    assert pausal(on_consonant) == spoken


def test_tanwin_fath_on_the_carrier_phrase_final():
    assert pausal("قَرَأْتُ كِتَاباً مُفِيداً.", phrase_final_only=True) == "قَرَأْتُ كِتَاباً مُفِيدَا."


# The module drops the vowel and writes no sukūn in its place.
@pytest.mark.parametrize("marked,spoken,source", [
    # Ghalāyīnī vol. 2 p. 134: «قلت هُو وهي بإسكان الواو والياء»;
    # Wright II §230 Rem. b, p. 373: pausal form of هُوَ is هُو.
    ("هُوَ", "هُو", "Ghalāyīnī v2 p134; Wright II §230"),
    ("هِيَ", "هِي", "Ghalāyīnī v2 p134"),
    # No source names proclitics: the rule applies to the end of the word.
    ("وَهُوَ", "وَهُو", "Ghalāyīnī v2 p134"),
    ("فَهِيَ", "فَهِي", "Ghalāyīnī v2 p134"),
    # Ghalāyīnī vol. 2 p. 133: mabnī words «وقفت عليه بالسكون أو بهاء السكت».
    ("ذَلِكَ", "ذَلِك", "Ghalāyīnī v2 p133"),
    ("بِذَلِكَ", "بِذَلِك", "Ghalāyīnī v2 p133"),
    ("حَيْثُ", "حَيْث", "Ghalāyīnī v2 p133 (حيث)"),
    ("نَحْنُ", "نَحْن", "Ghalāyīnī v2 p133 (pronouns)"),
    ("أَنْتَ", "أَنْت", "Ghalāyīnī v2 p133 (أنتْ)"),
    # Ibn ʿAqīl vol. 2 p. 518: قبل and بعد take no hāʾ al-sakt, only sukūn.
    ("قَبْلُ", "قَبْل", "Ibn ʿAqīl v2 p518"),
    # Ghalāyīnī vol. 2 p. 126 lists أين among words paused by dropping the vowel.
    ("أَيْنَ", "أَيْن", "Ghalāyīnī v2 p126"),
    # Wright II §230 Rem. b: the pausal form of أَنَا is أَنَا (long vowel).
    ("أَنَا", "أَنَا", "Wright II §230"),
    ("الَّذِي", "الَّذِي", "ends in a long vowel"),
])
def test_mabni_words_lose_the_final_vowel(marked, spoken, source):
    assert pausal(marked) == spoken, source


# ─── scope ──────────────────────────────────────────────────────────────

def test_non_arabic_passes_through():
    assert pausal("BMW X5 2024 — 100%") == "BMW X5 2024 — 100%"


def test_mixed_script_only_touches_the_arabic():
    assert pausal("سَيَّارَةُ BMW") == "سَيَّارَة BMW"


def test_undiacritized_text_is_unchanged():
    """Nothing to drop — the transform never adds or guesses."""
    assert pausal("كتاب جميل") == "كتاب جميل"


def test_idempotent():
    once = pausal("كِتَابٌ جَمِيلٌ جِدًّا")
    assert pausal(once) == once


# ─── phrase_final_only: literal classical waqf ──────────────────────────

def test_phrase_final_only_pauses_at_the_pause():
    """Literal waqf: only the word standing at the pause loses its ending."""
    assert pausal("كِتَابٌ جَمِيلٌ", phrase_final_only=True) == "كِتَابٌ جَمِيل"


def test_phrase_final_only_respects_sentence_punctuation():
    out = pausal("جَاءَ الْوَلَدُ. رَأَيْتُ الْبِنْتَ.", phrase_final_only=True)
    assert out == "جَاءَ الْوَلَد. رَأَيْتُ الْبِنْت."


# ─── the Diacritizer surface ────────────────────────────────────────────

def test_diacritizer_waqf_flag_suppresses_irab():
    """The model restores the full endings; waqf=True takes them back off."""
    full = Diacritizer("rawi-v2-int8")
    spoken = Diacritizer("rawi-v2-int8", waqf=True)
    text = "بسم الله الرحمن الرحيم"
    assert spoken.diacritize(text) == pausal(full.diacritize(text))


def test_diacritizer_defaults_to_the_full_form():
    d = Diacritizer("rawi-v2-int8")
    assert d.waqf is False


# ─── issue #51 ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("marked,spoken", [
    ("مَدْرَسَةً", "مَدْرَسَة"),
    ("مَدْرَسَةٌ", "مَدْرَسَة"),
    ("مَدْرَسَةٍ", "مَدْرَسَة"),
    ("كِتَابًا", "كِتَابَا"),
    ("هُوَ", "هُو"),
    ("هِيَ", "هِي"),
    ("وَهُوَ", "وَهُو"),
    ("فَهِيَ", "فَهِي"),
    ("زَهْوٌ", "زَهْو"),
    ("دَخَلْتُ مَدْرَسَةً", "دَخَلْت مَدْرَسَة"),
    ("قَالَ وَهُوَ", "قَال وَهُو"),
    ("قَالَتْ فَهِيَ", "قَالَتْ فَهِي"),
])
# Pronoun rows: Ghalāyīnī vol. 2 p. 134; Wright II §230 Rem. b, p. 373.
def test_ta_marbuta_tanwin_fath_and_prefixed_pronoun(marked, spoken):
    assert pausal(marked) == spoken
    assert pausal(marked, phrase_final_only=True).endswith(spoken.split()[-1])


def test_scope_unchanged_phrase_final_only():
    """phrase_final_only changes only the last word of each phrase."""
    out = pausal("قَالَ هُوَ. رَأَيْتُ ذَلِكَ", phrase_final_only=True)
    assert out == "قَالَ هُو. رَأَيْتُ ذَلِك"
    assert pausal("هُوَ قَالَ ذَلِكَ") == "هُو قَال ذَلِك"
