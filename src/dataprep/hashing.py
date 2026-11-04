"""64 位哈希工具：MinHash 与 LSH banding 共用。

为什么不直接用 Python 内置 ``hash()``：它是进程随机的（PYTHONHASHSEED），
跑两次结果不一样，实验就不可复现了。这里统一用 blake2b 取 8 字节。
"""

from __future__ import annotations

import hashlib

import numpy as np

# splitmix64 的常量，用于把"一个哈希值 + 一个种子"扩散成独立哈希函数
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)


def hash64(text: str, seed: int = 0) -> int:
    """稳定 64 位哈希（跨进程、跨机器一致）。"""
    data = text.encode("utf-8") if isinstance(text, str) else text
    if seed:
        data = seed.to_bytes(8, "little", signed=False) + data
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def hash64_batch(items: list[str], seed: int = 0) -> np.ndarray:
    return np.array([hash64(s, seed) for s in items], dtype=np.uint64)


def splitmix64(x: np.ndarray) -> np.ndarray:
    """向量化 splitmix64：把 uint64 打散成另一个 uint64。

    numpy 对 uint64 的加减乘都是模 2^64 回绕，正好是我们要的。
    """
    with np.errstate(over="ignore"):
        z = x + _GOLDEN
        z = (z ^ (z >> _S30)) * _M1
        z = (z ^ (z >> _S27)) * _M2
        return z ^ (z >> _S31)


def permutation_seeds(n: int, seed: int = 0) -> np.ndarray:
    """生成 n 个互不相同的 uint64 种子，作为 n 个独立哈希函数。"""
    rng = np.random.default_rng(seed)
    return rng.integers(1, 2**63 - 1, size=n, dtype=np.int64).astype(np.uint64)


def band_hash(values: np.ndarray) -> int:
    """把一段签名（一个 band）压成一个可比较的整数键。"""
    return hash64(values.astype(np.uint64).tobytes())
