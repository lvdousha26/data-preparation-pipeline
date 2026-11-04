"""Shingling + MinHash —— 文档级去重的第一半

PPT 第 7–8 页的配置：5-gram（词级）shingle → 112 个哈希函数取最小值 →
112 个整数的签名（448 B/文档）。15B 文档 × 448B ≈ 6 TB 签名。

核心性质（第 8 页）：``Pr[sig_h(A) == sig_h(B)] = Jaccard(A, B)``。
即每个哈希函数都是相似度的一次独立伯努利采样，112 个就是 112 次采样。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..hashing import hash64_batch, permutation_seeds, splitmix64

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """词级切分。生产环境还会做小写化/去重音/数字归一，这里保持最小化。"""
    return _TOKEN_RE.findall(text.lower())


def shingles(text_or_tokens, k: int = 5) -> set[str]:
    """滑窗 k-gram。

    "the cat sat on the mat", k=5
    -> {"the cat sat on the", "cat sat on the mat"}
    """
    tokens = text_or_tokens if isinstance(text_or_tokens, list) else tokenize(text_or_tokens)
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def signature(shingles_set: set[str], num_hashes: int = 112, seed: int = 0) -> np.ndarray:
    """计算 MinHash 签名。

    对每个哈希函数 i：先把每个 shingle 哈希成 64 位，再与种子 i 做 splitmix64
    扩散，取最小值。等价于 h_i(x) = 一个独立的随机置换，但向量化后是
    ``num_hashes`` 次 numpy 归约，而不是纯 Python 双重循环。
    """
    if not shingles_set:
        # 空文档给一个"永不匹配"的签名
        return np.full(num_hashes, np.iinfo(np.uint64).max, dtype=np.uint64)

    base = hash64_batch(sorted(shingles_set))
    seeds = permutation_seeds(num_hashes, seed=seed)
    sig = np.empty(num_hashes, dtype=np.uint64)
    for i in range(num_hashes):
        sig[i] = int(splitmix64(base ^ seeds[i]).min())
    return sig


def signature_from_tokens(tokens: list[str], k: int = 5, num_hashes: int = 112,
                          seed: int = 0) -> np.ndarray:
    return signature(shingles(tokens, k), num_hashes=num_hashes, seed=seed)


def jaccard_exact(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def jaccard_estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """用签名直接估相似度：相等位置的比例。"""
    if len(sig_a) != len(sig_b) or len(sig_a) == 0:
        return 0.0
    return float(np.mean(sig_a == sig_b))


def match_probability(s: float, bands: int, rows: int) -> float:
    """LSH 候选概率：P = 1 - (1 - s^r)^b

    PPT 第 9 页拿它算 FineWeb 的 (b=14, r=8) 曲线：
    s=0.70 -> 56%，0.75 -> 77%，0.80 -> 92%，0.85 -> 98.8%
    """
    if bands <= 0 or rows <= 0:
        return 0.0
    return 1.0 - (1.0 - s ** rows) ** bands


@dataclass(frozen=True)
class MinHashConfig:
    """与 PPT 第 7 页右侧那张配置卡一一对应。"""

    shingle_size: int = 5
    num_hashes: int = 112
    bands: int = 14
    rows: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.bands * self.rows != self.num_hashes:
            raise ValueError(
                f"bands({self.bands}) × rows({self.rows}) 必须等于 "
                f"num_hashes({self.num_hashes})"
            )

    def probability_table(self, grid=(0.70, 0.75, 0.80, 0.85)) -> dict[float, float]:
        return {s: round(match_probability(s, self.bands, self.rows), 4) for s in grid}

    def signature_bytes(self) -> int:
        return self.num_hashes * 4
