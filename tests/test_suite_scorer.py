"""benchmarks/suite.py: each expected count is worked out by hand from the two strings."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "suite", Path(__file__).resolve().parent.parent / "benchmarks" / "suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def _some(counts, **expected):
    assert {k: counts[k] for k in expected} == expected


def test_a_wrong_case_ending_is_one_letter_and_one_word():
    # ذ ه ب | ا ل و ل د: 8 letters, 2 case endings, the bare alef has no gold mark
    _some(suite.score("ذَهَبَ الْوَلَدَ", "ذَهَبَ الْوَلَدُ"),
          letters=8, err=1, core_letters=6, core_err=0, marked=7, marked_err=1,
          words=2, word_err=1, word_core_err=0, misaligned=0, crashed=0)


def test_a_wrong_mark_inside_the_word_counts_with_and_without_the_case_ending():
    _some(suite.score("ذَهِبَ", "ذَهَبَ"), letters=3, err=1, core_err=1, word_err=1, word_core_err=1)


def test_the_order_of_shadda_and_vowel_does_not_count():
    _some(suite.score("مُدَرِّس", "مُدَرِّس"), letters=4, err=0)


def test_a_missing_mark_is_an_error_and_an_added_mark_on_a_bare_letter_too():
    _some(suite.score("كتب", "كَتَبَ"), err=3, marked=3, marked_err=3)
    _some(suite.score("كَتَبَ", "كتب"), err=3, marked=0, marked_err=0)


def test_sukun_and_no_mark_are_the_same_only_in_the_sukun_free_count():
    _some(suite.score("مِن", "مِنْ"), err=1, sukun_free_err=0)
    _some(suite.score("مَنْ", "مِن"), err=2, sukun_free_err=1)


def test_text_that_is_not_arabic_is_not_scored():
    _some(suite.score("abc 123 كَتَبَ .", "abc 123 كَتَبَ ."), letters=3, words=1, err=0)


def test_the_dagger_alef_has_its_own_counts():
    _some(suite.score("هَذَا", "هَٰذَا"), err=0, gold_dagger=1, pred_dagger=0, dagger_hit=0)
    _some(suite.score("هَٰذَا", "هَٰذَا"), err=0, gold_dagger=1, pred_dagger=1, dagger_hit=1)
    _some(suite.score("هَذَٰا", "هَٰذَا"), err=0, gold_dagger=1, pred_dagger=1, dagger_hit=0)


def test_a_mark_after_a_character_that_is_no_letter_belongs_to_no_letter():
    _some(suite.score("كَ1َتَ", "كَ1تَ"), letters=2, err=0)


def test_another_spacing_is_misaligned():
    _some(suite.score("فِي الْبَيْتِ", "فِي الْ بَيْتِ"), misaligned=1, word_err=3)


def test_a_restored_hamza_is_a_changed_letter_and_no_mark_error():
    _some(suite.score("أَكَلَ", "اَكَلَ"), err=0, letter_changed=1, misaligned=0)
    _some(suite.score("مُبْدِئ", "مُبْدِي"), err=0, letter_changed=1, misaligned=0)
    _some(suite.score("مُؤْمِن", "مُوْمِن"), err=0, letter_changed=1, misaligned=0)


def test_other_letters_make_each_letter_and_word_an_error():
    _some(suite.score("ذَهَبَ الْمَدْرَسَةُ", "ذَهَبَ الْمَدْرَسَهُ"),
          letters=10, err=10, sukun_free_err=10, core_err=8, marked=9, marked_err=9, words=2, word_err=2, word_core_err=2, misaligned=1, crashed=0)


def test_a_model_that_raised_is_crashed_and_all_wrong():
    _some(suite.score(None, "ذَهَبَ"), err=3, word_err=1, misaligned=0, crashed=1)


def _rows(*pairs):
    return [[letters, err] + [0] * (len(suite.COUNTS) - 2) for letters, err in pairs]


def test_summarize_gives_the_rate_over_all_letters_and_a_fixed_interval():
    rows = _rows((10, 1), (30, 0), (10, 4), (50, 5))
    first, second = suite.summarize(rows), suite.summarize(rows)
    assert first["der"]["value"] == pytest.approx(10 / 100)
    assert first["counts"]["letters"] == 100
    lo, hi = first["der"]["ci95"]
    assert 0 <= lo < 0.1 < hi <= 0.4
    assert first == second


def test_mcnemar_is_the_exact_binomial_p():
    assert suite.mcnemar(1, 8) == pytest.approx(2 * (1 + 9) / 2 ** 9)
    assert suite.mcnemar(5, 5) == 1.0
    assert suite.mcnemar(0, 0) == 1.0
    assert suite.mcnemar(0, 6) == pytest.approx(2 / 2 ** 6)


def test_compare_counts_the_sentences_only_one_model_got_wrong():
    a = {"set": {"name": "s"}, "model": {"name": "a"}, "sentences": _rows((10, 1), (10, 0), (10, 2), (10, 0))}
    b = {"set": {"name": "s"}, "model": {"name": "b"}, "sentences": _rows((10, 0), (10, 0), (10, 0), (10, 3))}
    out = suite.compare(a, b)
    assert out["mcnemar"] == {"only_a_wrong": 2, "only_b_wrong": 1, "p": 1.0}
    assert out["der"]["difference"] == pytest.approx(3 / 40 - 3 / 40)


def test_compare_gives_the_second_file_minus_the_first_and_leaves_out_sentences_both_got_wrong():
    a = {"set": {"name": "s"}, "model": {"name": "a"}, "sentences": _rows((10, 1), (10, 1), (10, 0), (10, 0))}
    b = {"set": {"name": "s"}, "model": {"name": "b"}, "sentences": _rows((10, 4), (10, 0), (10, 0), (10, 5))}
    out = suite.compare(a, b)
    assert out["der"]["difference"] == pytest.approx(9 / 40 - 2 / 40)
    assert out["der"]["ci95"][0] <= out["der"]["difference"] <= out["der"]["ci95"][1]
    assert out["mcnemar"] == {"only_a_wrong": 1, "only_b_wrong": 1, "p": 1.0}
    assert suite.compare(a, a)["der"] == {"difference": 0.0, "ci95": [0.0, 0.0]}
    with pytest.raises(ValueError, match="no sentence"):
        suite.compare({**a, "sentences": []}, {**b, "sentences": []})
    with pytest.raises(ValueError, match="different sets"):
        suite.compare(a, {**b, "set": {"name": "t"}})


@pytest.mark.parametrize("other", [{"sha256": "y", "sentences": 4}, {"sha256": "x", "sentences": 3}])
def test_compare_refuses_the_same_name_with_another_file_or_another_length(other):
    rows = _rows((10, 1), (10, 0), (10, 2), (10, 0))
    a = {"set": {"name": "s", "sha256": "x", "sentences": 4}, "model": {"name": "a"}, "sentences": rows}
    assert suite.compare(a, {**a, "model": {"name": "b"}})["mcnemar"]["p"] == 1.0
    with pytest.raises(ValueError, match="different sets"):
        suite.compare(a, {**a, "set": {"name": "s", **other}})


def test_the_model_input_has_no_combining_mark():
    # U+06D6 and U+06E1 are Quranic signs, U+0670 is the dagger alef
    assert suite.strip_marks("قَالَ\u06d6 هَٰذَا مِنْ\u06e1") == "قال هذا من"
    assert suite.strip_marks("أَكَلَ آمَنَ") == "أكل آمن"


def test_der_on_aligned_sentences_leaves_out_broken_sentences():
    rows = _rows((10, 1), (10, 10), (20, 2))
    rows[1][suite.COUNTS.index("misaligned")] = 1
    out = suite.summarize(rows)
    assert out["der"]["value"] == pytest.approx(13 / 40)
    assert out["der_aligned"] == pytest.approx(3 / 30)
    rows[0][suite.COUNTS.index("crashed")] = 1
    assert suite.summarize(rows)["der_aligned"] == pytest.approx(2 / 20)
    rows[2][suite.COUNTS.index("misaligned")] = 1
    assert suite.summarize(rows)["der_aligned"] is None


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="CPU affinity is a Linux call")
def test_run_builds_the_model_with_one_onnxruntime_thread_on_one_cpu_and_restores_both(tmp_path, monkeypatch):
    from text2tashkeel import _models

    monkeypatch.setenv("TT_ORT_THREADS", "7")
    gold = tmp_path / "set.txt"
    gold.write_text("كَتَبَ\n", "utf-8")
    seen = []
    real = _models._session

    def session(path, providers):
        seen.append((os.environ["TT_ORT_THREADS"], len(os.sched_getaffinity(0))))
        return real(path, providers)

    monkeypatch.setattr(_models, "_session", session)
    cpus = os.sched_getaffinity(0)
    for _ in range(2):   # the second run must build the model again and name its files again
        result = suite.run("tiny", str(gold), "rawi-v2-int8+rawi-int8")
        assert len(result["model"]["files"]) == 4
    assert seen and set(seen) == {("1", 1)}
    assert os.environ["TT_ORT_THREADS"] == "7" and os.sched_getaffinity(0) == cpus
    assert result["speed"]["onnxruntime_threads"] == 1 and result["speed"]["one_cpu"]


def test_run_scores_the_bundled_default_model_and_names_its_files(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCH_BOX", raising=False)
    gold = tmp_path / "set.txt"
    gold.write_text("ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ\n\nكَتَبَ\n", "utf-8")
    result = suite.run("tiny", str(gold), "rawi-ensemble")
    assert result["set"]["sentences"] == 2
    assert result["counts"]["letters"] == 18 + 3
    assert result["counts"]["crashed"] == 0 and result["counts"]["misaligned"] == 0
    assert [f["file"] for f in result["model"]["files"]] == ["rawi_ensemble.int8.onnx", "rawi_v2.vocab.json"]
    assert result["model"]["bytes"] == sum(f["bytes"] for f in result["model"]["files"]) > 1_000_000
    assert len(result["sentences"]) == 2 and len(result["sentences"][0]) == len(suite.COUNTS)
    assert result["speed"]["median_ms"] > 0
    assert result["speed"]["box"] == "unnamed" and result["speed"]["cpu"]
    assert result["der_aligned"] == result["der"]["value"]
    assert sum(result["confusion"]["all"].values()) == 18 + 3
    json.dumps(result)


def test_with_any_reference_the_closest_form_of_a_gold_word_counts():
    gold = "عَنْ/عَنِ الْعَرْشِ"
    _some(suite.score("عَنِ الْعَرْشِ", gold, any_reference=True), letters=7, words=2, err=0, word_err=0)
    _some(suite.score("عَنَ الْعَرْشِ", gold, any_reference=True), err=1, word_err=1, word_core_err=0)
    assert suite.bare_input(gold, True) == "عَنْ الْعَرْشِ"
    _some(suite.score("عَنِ الْعَرْشِ", suite.bare_input(gold, True)), err=1)


def _sets():
    sys.path.insert(0, str(Path(suite.__file__).parent))
    import sets
    return sets


def test_the_set_readers_drop_headings_blank_lines_and_verse_numbers():
    sets = _sets()
    assert sets._lines("# heading\nأَ بَ\n  \n\nتَ\n") == ["أَ بَ", "تَ"]
    assert sets._first_reference("عَنْ/عَنِ الْعَرْشِ\n") == ["عَنْ الْعَرْشِ"]
    assert sets._tanzil("1|1|بِسْمِ اللَّهِ\n114|6|مِنَ الْجِنَّةِ\n\n# Tanzil notice\n") == ["بِسْمِ اللَّهِ", "مِنَ الْجِنَّةِ"]


def test_load_checks_the_sha256_and_the_number_of_sentences(tmp_path, monkeypatch):
    import hashlib
    import io

    sets = _sets()
    data = "# h\nكَتَبَ\nذَهَبَ\n".encode()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(data)

    monkeypatch.setattr(sets.urllib.request, "urlopen", urlopen)
    good = sets.RegressionSet("https://example.org/set.txt", hashlib.sha256(data).hexdigest(), sets._lines, 2, "x", "no")
    monkeypatch.setitem(sets.SETS, "tiny", good)
    assert sets.load("tiny") == (good, ["كَتَبَ", "ذَهَبَ"])
    assert sets.load("tiny")[1] == ["كَتَبَ", "ذَهَبَ"] and calls == ["https://example.org/set.txt"]
    monkeypatch.setitem(sets.SETS, "tiny", sets.RegressionSet(good.url, "0" * 64, sets._lines, 2, "x", "no"))
    with pytest.raises(ValueError, match="sha256 of the download"):
        sets.load("tiny")
    monkeypatch.setitem(sets.SETS, "tiny", sets.RegressionSet(good.url, good.sha256, sets._lines, 3, "x", "no"))
    with pytest.raises(ValueError, match="2 sentences, expected 3"):
        sets.load("tiny")
    result = None
    monkeypatch.setitem(sets.SETS, "tiny", good)
    result = suite.run("tiny", None, "rawi-ensemble")
    assert result["set"] == {"name": "tiny", "sha256": good.sha256, "url": good.url, "licence": "x",
                             "in_rawi_training": "no", "sentences": 2}


def test_each_listed_set_has_a_pinned_url_and_a_sha256():
    sets = _sets()
    assert sorted(sets.SETS) == ["catt-gt", "clartts-test", "clartts-test-clean", "ours-test-sample", "quran-simple",
                                 "wikinews-2014", "wikinews-2014-clean", "wikinews-2024",
                                 "wikinews-2024-any-reference"]
    for name, s in sets.SETS.items():
        assert len(s.sha256) == 64 and s.sentences > 0 and s.in_rawi_training in ("no", "partly", "yes"), name
    assert [s.any_reference for s in sets.SETS.values()].count(True) == 1


def test_the_confusion_counts_gold_mark_then_predicted_mark_for_each_aligned_letter():
    from collections import Counter

    confusion = {"all": Counter(), "alef_before_lam": Counter()}
    suite.score("اَلْبَيْتُ مِنْ", "الْبَيْتِ مِن", confusion=confusion)
    assert confusion["all"] == {"none > fatha": 1, "sukun > sukun": 2, "fatha > fatha": 1, "kasra > damma": 1,
                                "kasra > kasra": 1, "none > sukun": 1}
    assert confusion["alef_before_lam"] == {"none > fatha": 1}
    suite.score("كتب", "كَتَبَ", confusion=confusion)                     # aligned: three more letters
    suite.score("كتبت", "كَتَبَ", confusion=confusion)                    # other letters: no count
    assert sum(confusion["all"].values()) == 7 + 3
    assert suite._label("\u0651\u064e") == "shadda+fatha" and suite._label("") == "none"


def test_the_set_in_the_repository_loads_with_no_network_and_its_clean_subset_keeps_the_listed_lines(monkeypatch):
    sets = _sets()

    def urlopen(request, timeout):
        raise AssertionError("a set in data/ needs no download")

    monkeypatch.setattr(sets.urllib.request, "urlopen", urlopen)
    _, whole = sets.load("clartts-test")
    _, clean = sets.load("clartts-test-clean")
    ids = json.loads((sets.DATA / "clean-ids.json").read_text("utf-8"))["clartts-test"]["clean_ids"]
    assert len(whole) == 205 and len(clean) == 66 == len(set(ids))
    assert clean[:2] == [whole[ids[0]], whole[ids[1]]] and ids == sorted(ids)
    assert "CC BY 4.0" in (sets.DATA / "clartts-test.NOTICE.txt").read_text("utf-8")
    other = sets.RegressionSet("clartts-test.txt", "0" * 64, sets._lines, 205, "x", "no")
    monkeypatch.setitem(sets.SETS, "clartts-test", other)
    with pytest.raises(ValueError, match="another sha256"):
        sets.load("clartts-test")
    for name in ("wikinews-2014-clean", "clartts-test-clean"):
        known = sets.SETS[name]
        listed = json.loads((sets.DATA / "clean-ids.json").read_text("utf-8"))[known.clean_ids]
        assert listed["file_sha256"] == known.sha256 and len(listed["clean_ids"]) == known.sentences
