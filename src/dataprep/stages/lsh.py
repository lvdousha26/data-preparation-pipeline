"""LSH Banding —— 把 O(n²) 的成对比较压成 O(n)

PPT 第 10 页的 MapReduce 伪代码，这里逐行对应：

MAP
    输入 (doc_id, signature[112])
    for band in 0..13: emit(((band, hash(sig[band*8:(band+1)*8])), doc_id))
    每篇文档发出 14 个键值对
REDUCE
    key = (band_idx, band_hash)，values = [doc_1, doc_2, ...]
    组内两两配对 -> 候选重复对

"Documents never directly compared → O(n) vs O(n²)"。

这里的 ``map_bands`` / ``reduce_bands`` 就是一对无状态的 map / reduce 函数，
可以直接喂给 Spark 的 ``map``/``groupByKey``；本文件的 executor 只是单机版本。
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Iterable, Iterator

import numpy as np

from ..hashing import band_hash


def band_keys(sig: np.ndarray, bands: int, rows: int) -> list[tuple[int, int]]:
    """把 112 维签名切成 14 个 band，每个 band 压成一个整数键。"""
    return [
        (b, band_hash(sig[b * rows:(b + 1) * rows]))
        for b in range(bands)
    ]


# --------------------------------------------------------------------------- #
# Map / Reduce
# --------------------------------------------------------------------------- #
def map_bands(doc_id: str, sig: np.ndarray, bands: int, rows: int
              ) -> Iterator[tuple[tuple[int, int], str]]:
    """MAP：一篇文档 -> bands 个 (key, doc_id)。"""
    for b, key in band_keys(sig, bands, rows):
        yield (b, key), doc_id


def reduce_bands(pairs: Iterable[tuple[tuple[int, int], str]]
                 ) -> Iterator[tuple[str, str]]:
    """REDUCE：同 key 的文档两两配对，产出候选重复对。

    这就是 shuffle + groupByKey 之后的 reducer。
    """
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for key, doc_id in pairs:
        buckets[key].append(doc_id)
    for _, docs in buckets.items():
        if len(docs) >= 2:
            # 同一篇文档可能在一个 band 里重复出现（不会，签名唯一），保险去重
            uniq = sorted(set(docs))
            if len(uniq) >= 2:
                yield from combinations(uniq, 2)


class LocalExecutor:
    """单机版 MapReduce：用来跑 demo。

    真实规模下换成 Spark：
        rdd.flatMap(lambda kv: map_bands(*kv, ...)).groupByKey().flatMap(...)
    """

    def __init__(self):
        self.map_outputs = 0

    def run(self, signatures: dict[str, np.ndarray], bands: int, rows: int
            ) -> list[tuple[str, str]]:
        def _gen():
            for doc_id, sig in signatures.items():
                for kv in map_bands(doc_id, sig, bands, rows):
                    self.map_outputs += 1
                    yield kv

        pairs = list(reduce_bands(_gen()))
        # 一个文档对可能命中多个 band，去重（用有序元组做键）
        return sorted(set(pairs))


def candidate_pairs(signatures: dict[str, np.ndarray], bands: int = 14,
                    rows: int = 8) -> list[tuple[str, str]]:
    return LocalExecutor().run(signatures, bands, rows)


def band_collision_stats(signatures: dict[str, np.ndarray], bands: int,
                         rows: int) -> dict[str, float]:
    """banding 的桶大小分布 —— 诊断"参数是不是太松/太紧"。"""
    sizes: dict[tuple[int, int], int] = defaultdict(int)
    for sig in signatures.values():
        for key in band_keys(sig, bands, rows):
            sizes[key] += 1
    if not sizes:
        return {"buckets": 0, "max_bucket": 0, "mean_bucket": 0.0,
                "collision_rate": 0.0}
    vals = list(sizes.values())
    collided = sum(v for v in vals if v >= 2)
    total = sum(vals)
    return {
        "buckets": len(vals),
        "max_bucket": max(vals),
        "mean_bucket": round(total / len(vals), 4),
        "collision_rate": round(collided / total, 4) if total else 0.0,
    }
