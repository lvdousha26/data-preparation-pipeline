"""打包（best-fit bin packing）、FIM、去污染与配置。"""

import numpy as np
import pytest

from dataprep.config import load_config
from dataprep.stages.decontaminate import find_contamination, ngram_set
from dataprep.stages.pack import apply_fim, best_fit_pack, split_overlong
from dataprep.stages.tokenizer import BPETokenizer


def test_best_fit_packs_tight():
    segs = [("a", 300), ("b", 300), ("c", 200), ("d", 200), ("e", 200)]
    bins = best_fit_pack(segs, capacity=500)
    used = [sum(l for _, l in b) for b in bins]
    assert all(u <= 500 for u in used)
    assert sum(used) == 1200
    # 最优是 3 箱（500+500+200）；best-fit 应该达到或接近
    assert len(bins) <= 4


def test_best_fit_respects_capacity():
    rng = np.random.default_rng(0)
    segs = [(f"s{i}", int(x)) for i, x in enumerate(rng.integers(20, 400, 300))]
    bins = best_fit_pack(segs, 512)
    for b in bins:
        assert sum(l for _, l in b) <= 512
    total = sum(l for _, l in segs)
    assert sum(sum(l for _, l in b) for b in bins) == total


def test_split_overlong_policies():
    ids = list(range(100))
    assert split_overlong(ids, 40, "truncate", 0) == [ids[:40]]
    parts = split_overlong(ids, 40, "split", 0)
    assert parts == [ids[:40], ids[40:80], ids[80:]]
    assert split_overlong(ids, 40, "drop", 0) == []
    assert split_overlong(ids[:10], 40, "split", 0) == [ids[:10]]


@pytest.mark.parametrize("seq_len", [1, 8, 15, 16, 40])
def test_split_keeps_full_windows_and_drops_only_short_tail(seq_len):
    ids = list(range(2 * seq_len))
    expected = [ids[:seq_len], ids[seq_len:]]
    assert split_overlong(ids, seq_len, "split", 0) == expected
    if seq_len > 1:
        assert split_overlong(ids + [0], seq_len, "split", 0) == expected


@pytest.mark.parametrize("seq_len", [0, -1])
def test_split_rejects_invalid_window(seq_len):
    with pytest.raises(ValueError, match="seq_len"):
        split_overlong([1, 2], seq_len, "split", 0)


def test_fim_structure():
    tok = BPETokenizer()
    tok.train(["fill in the middle code test"] * 20, vocab_size=300, min_frequency=1)
    import random
    rng = random.Random(0)
    ids = list(range(50, 100))
    out = apply_fim(ids, rng, eot=tok.special_tokens["<|endoftext|>"],
                    fim_begin=tok.special_tokens["<|fim_begin|>"],
                    fim_hole=tok.special_tokens["<|fim_hole|>"],
                    fim_end=tok.special_tokens["<|fim_end|>"])
    assert out[0] == tok.special_tokens["<|fim_begin|>"]
    assert out.count(tok.special_tokens["<|fim_hole|>"]) == 1
    assert out.count(tok.special_tokens["<|fim_end|>"]) == 1
    assert out[-1] == tok.special_tokens["<|endoftext|>"]
    # prefix / middle 内容都在，只是换了顺序
    inner = [i for i in out if 50 <= i < 100]
    assert sorted(inner) == sorted(ids)


def test_ngram_detection():
    bench = [["what", "is", "the", "derivative", "of", "x", "squared", "with",
              "respect", "to", "x", "answer", "two", "x"]]
    grams = ngram_set(bench, 8)
    doc = ("practice question here what is the derivative of x squared with "
           "respect to x answer two x plus more words").split()
    assert find_contamination(doc, {"mmlu": grams}, 8) == ["mmlu"]
    assert find_contamination(["totally", "unrelated", "words"] * 5,
                              {"mmlu": grams}, 8) == []


def test_config_overrides():
    cfg = load_config(None).with_overrides(
        ["dedup_doc.bands=20", "heuristics.gopher=false", "mix.ratios={web: 1.0}"])
    assert cfg.dedup_doc.bands == 20
    assert cfg.heuristics.gopher is False
    assert cfg.mix.ratios == {"web": 1.0}
    assert cfg.dedup_doc.num_hashes == 112  # 未覆盖的项保持默认
