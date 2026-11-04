"""LSH banding + Union-Find：候选对与传递闭包。"""

import numpy as np

from dataprep.stages.lsh import LocalExecutor, band_keys, candidate_pairs
from dataprep.stages.minhash import shingles, signature
from dataprep.stages.unionfind import UnionFind


def _sig(text, seed=0):
    return signature(shingles(text), num_hashes=112, seed=seed)


def test_band_keys_count():
    sig = _sig("some reasonably long sentence about dogs and cats playing together")
    keys = band_keys(sig, bands=14, rows=8)
    assert len(keys) == 14
    assert all(isinstance(k, tuple) and len(k) == 2 for k in keys)


def test_identical_documents_share_bands():
    a = _sig("the quick brown fox jumps over the lazy dog again and again")
    b = _sig("the quick brown fox jumps over the lazy dog again and again")
    ka = set(band_keys(a, 14, 8))
    kb = set(band_keys(b, 14, 8))
    assert ka & kb, "完全相同的文档至少要共享一个 band"


def test_candidate_pairs_finds_duplicates():
    base = ("an article about the history of salt trade and its effect on cities "
            "and merchants across the continent")
    sigs = {
        "a": _sig(base),
        "b": _sig(base),                      # 精确重复
        "c": _sig(base + " plus a little extra tail sentence here"),
        "d": _sig("something completely different about quantum chemistry and lasers"),
    }
    pairs = set(candidate_pairs(sigs, bands=14, rows=8))
    assert ("a", "b") in pairs
    assert ("a", "c") in pairs or ("a", "c") in pairs
    assert not any("d" in p for p in pairs)


def test_executor_counts_map_outputs():
    sigs = {"a": _sig("one text about apples and pears in the market"),
            "b": _sig("one text about apples and pears in the market")}
    ex = LocalExecutor()
    pairs = ex.run(sigs, 14, 8)
    assert ex.map_outputs == 2 * 14          # 每篇 14 个 band
    assert pairs == [("a", "b")]


def test_unionfind_transitive_closure():
    """PPT 第 11 页：A~B, B~C -> 三篇都算重复，每簇只留一篇。"""
    uf = UnionFind(["A", "B", "C", "D", "E"])
    uf.union("A", "B")
    uf.union("B", "C")
    uf.union("D", "E")
    assert uf.connected("A", "C")
    assert not uf.connected("A", "D")
    comps = uf.components()
    assert sorted(map(len, comps)) == [2, 3]
    assert uf.n_merges == 3


def test_unionfind_deterministic_components():
    uf = UnionFind(["b", "a", "c"])
    uf.union("a", "b")
    comps = uf.components()
    assert comps == [["a", "b"], ["c"]]
