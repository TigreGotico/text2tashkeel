"""Diacritizer(threads=) builds a deterministic onnxruntime session."""
import onnxruntime as ort

from text2tashkeel import Diacritizer
from tests.test_logits_contract import GOLDEN, masked_argmax


def test_one_thread_gives_a_sequential_single_thread_session():
    opts = Diacritizer("rawi-ensemble", threads=1)._load().sess.get_session_options()
    assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == (1, 1)
    assert opts.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL


def test_two_thread_counts_do_not_share_a_session():
    one = Diacritizer("rawi-ensemble", threads=1)._load().sess
    two = Diacritizer("rawi-ensemble", threads=2)._load().sess
    assert one is not two
    assert two.get_session_options().intra_op_num_threads == 2


def test_one_thread_matches_the_int8_golden_file():
    d = Diacritizer("rawi-ensemble", threads=1)
    for row in GOLDEN["inputs"]:
        bare, logits, classes = d.logits(row["text"])
        for mode, flags in GOLDEN["modes"].items():
            got = masked_argmax(row["text"], logits, classes, *flags) if bare else []
            assert [g for g, w in zip(got, row["int8"][mode]) if w != -1] == \
                [w for w in row["int8"][mode] if w != -1], (row["text"], mode)
