"""MinHash / Shingling：核心性质与 PPT 数值的对齐测试。"""

import numpy as np
import pytest

from dataprep.stages.minhash import (
    MinHashConfig,
    jaccard_estimate,
    jaccard_exact,
    match_probability,
    shingles,
    signature,
    tokenize,
)


def test_shingles_slide_example():
    s = shingles("the cat sat on the mat", k=5)
    assert s == {"the cat sat on the", "cat sat on the mat"}


def test_tokenize_lowercases():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_signature_is_deterministic():
    sh = shingles("a b c d e f g h")
    s1 = signature(sh, num_hashes=112, seed=0)
    s2 = signature(sh, num_hashes=112, seed=0)
    assert np.array_equal(s1, s2)


def test_signature_estimates_jaccard():
    """Pr[sig_h(A)==sig_h(B)] = Jaccard(A,B)，112 次采样误差应在几个百分点内。"""
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(400)]
    a_sh = {" ".join(words[i:i + 5]) for i in range(0, 380)}
    # 构造 Jaccard ≈ 0.8 的文档：保留 80% 的 shingle，加 20% 新的
    keep = sorted(a_sh)[: int(len(a_sh) * 0.8)]
    new_words = [f"x{i}" for i in range(400)]
    b_extra = {" ".join(new_words[i:i + 5]) for i in range(len(keep))}
    b_sh = set(keep) | b_extra

    target = jaccard_exact(a_sh, b_sh)
    sig_a = signature(a_sh, num_hashes=112, seed=1)
    sig_b = signature(b_sh, num_hashes=112, seed=1)
    est = jaccard_estimate(sig_a, sig_b)
    # 112 个哈希的标准误差 ~ sqrt(p(1-p)/112) ≈ 0.038，放宽到 0.1
    assert abs(est - target) < 0.10


def test_match_probability_matches_slide():
    """PPT 第 9 页：FineWeb (b=14, r=8) 的四档概率。"""
    assert match_probability(0.70, 14, 8) == pytest.approx(0.5645, abs=1e-3)
    assert match_probability(0.75, 14, 8) == pytest.approx(0.7716, abs=1e-3)
    assert match_probability(0.80, 14, 8) == pytest.approx(0.9235, abs=1e-3)
    assert match_probability(0.85, 14, 8) == pytest.approx(0.9884, abs=1e-3)


def test_minhash_config_consistency():
    with pytest.raises(ValueError):
        MinHashConfig(num_hashes=112, bands=10, rows=8)
    cfg = MinHashConfig()
    assert cfg.signature_bytes() == 448
