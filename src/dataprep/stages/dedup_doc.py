"""Stage 2b · 文档级去重（Shingling → MinHash → LSH → 传递闭包）

顺序严格照 PPT 第 8 页底部那排小标签：
``Shingling + MinHash → LSH Banding → Connected Components``。

为什么这级值得单独做：PPT 第 5 页的数据 —— 单个 Common Crawl dump 内
~22% 是重复，跨 91 个 dump 累计 ~90%。不去重，模型会在同样的句子上反复
过拟合，等效于浪费算力。

"keep" 策略：FineWeb 的做法是同一个簇里随机留一篇。这里做成可配置，
并固定随机种子 —— 否则每次跑出来的数据集都不一样，消融没法比。
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable

import numpy as np

from ..config import Config
from ..io import Dataset, Doc, StageStats, Stopwatch, estimate_tokens
from . import minhash as mh
from . import lsh
from .unionfind import UnionFind

_KEEPERS: dict[str, Callable[[list[Doc]], Doc]] = {
    "shortest": lambda group: min(group, key=lambda d: (len(d["text"]), d["id"])),
    "longest": lambda group: max(group, key=lambda d: (len(d["text"]), d["id"])),
    "first": lambda group: min(group, key=lambda d: d["id"]),
}


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.dedup_doc
    stats = StageStats(stage="dedup_doc")

    docs: list[Doc] = list(ds_in.iter_docs())
    stats.docs_in = len(docs)
    stats.tokens_in = sum(estimate_tokens(d.get("text", "")) for d in docs)

    if not conf.get("enabled", True) or len(docs) < 2:
        ds_out.write_docs(docs)
        stats.docs_out = len(docs)
        stats.tokens_out = stats.tokens_in
        stats.details = {"skipped": True}
        ds_out.write_stats(stats)
        return stats

    mcfg = mh.MinHashConfig(
        shingle_size=int(conf.shingle_size),
        num_hashes=int(conf.num_hashes),
        bands=int(conf.bands),
        rows=int(conf.rows),
        seed=int(cfg.seed),
    )

    # ---- 1. Shingling + MinHash ---------------------------------------- #
    with Stopwatch() as sw_sig:
        sigs: dict[str, np.ndarray] = {}
        shingle_sets: dict[str, set[str]] = {}
        for d in docs:
            s = mh.shingles(d["text"], mcfg.shingle_size)
            shingle_sets[d["id"]] = s
            sigs[d["id"]] = mh.signature(s, mcfg.num_hashes, seed=mcfg.seed)

    # ---- 2. LSH banding -> 候选对 -------------------------------------- #
    with Stopwatch() as sw_lsh:
        pairs = lsh.candidate_pairs(sigs, mcfg.bands, mcfg.rows)
        bstats = lsh.band_collision_stats(sigs, mcfg.bands, mcfg.rows)

    # ---- 3. 可选：精确 Jaccard 复核 ------------------------------------ #
    verified: list[tuple[str, str]] = []
    rejected = 0
    if conf.get("verify_jaccard", False):
        thr = float(conf.get("jaccard_threshold", 0.75))
        for a, b in pairs:
            if mh.jaccard_exact(shingle_sets[a], shingle_sets[b]) >= thr:
                verified.append((a, b))
            else:
                rejected += 1
    else:
        # FineWeb: 候选对直接进 Union-Find，14×8 的 banding 结果被当作可信
        verified = pairs

    # ---- 4. 连通分量 ------------------------------------------------ #
    with Stopwatch() as sw_uf:
        uf = UnionFind([d["id"] for d in docs])
        for a, b in verified:
            uf.union(a, b)
        comps = uf.components()

    # ---- 5. 每簇留一篇 ---------------------------------------------- #
    by_id = {d["id"]: d for d in docs}
    rng = random.Random(int(cfg.seed))
    keep_mode = conf.get("keep", "random")
    kept_ids: set[str] = set()
    cluster_sizes: list[int] = []
    removed = 0
    for comp in comps:
        cluster_sizes.append(len(comp))
        if len(comp) == 1:
            kept_ids.add(comp[0])
            continue
        group = [by_id[i] for i in comp]
        if keep_mode in _KEEPERS:
            chosen = _KEEPERS[keep_mode](group)
        else:
            chosen = rng.choice(sorted(group, key=lambda d: d["id"]))
        kept_ids.add(chosen["id"])
        removed += len(comp) - 1

    out = [d for d in docs if d["id"] in kept_ids]
    for d in out:
        # 把簇大小写进 meta，后面配比时可以按"文档独特性"加权
        d.setdefault("meta", {})
    ds_out.write_docs(out)

    stats.docs_out = len(out)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in out)
    stats.drop("doc_duplicate", removed)
    stats.elapsed_s = round(sw_sig.elapsed + sw_lsh.elapsed + sw_uf.elapsed, 3)

    dup_clusters = [c for c in cluster_sizes if c > 1]
    stats.details = {
        "config": {
            "shingle_size": mcfg.shingle_size,
            "num_hashes": mcfg.num_hashes,
            "bands": mcfg.bands,
            "rows": mcfg.rows,
            "similarity_target": 0.75,
        },
        "signature_bytes_per_doc": mcfg.signature_bytes(),
        "signature_storage_mb": round(len(docs) * mcfg.signature_bytes() / 1e6, 3),
        "candidate_pairs": len(pairs),
        "pairs_after_verify": len(verified),
        "pairs_rejected_by_verify": rejected,
        "clusters_total": len(comps),
        "clusters_duplicated": len(dup_clusters),
        "largest_cluster": max(cluster_sizes) if cluster_sizes else 0,
        "mean_cluster": round(sum(cluster_sizes) / len(cluster_sizes), 3) if cluster_sizes else 0,
        "cluster_size_hist": dict(sorted(Counter(cluster_sizes).items())),
        "band_stats": bstats,
        "match_probability": mcfg.probability_table(),
        "keep_strategy": keep_mode,
        "timing_s": {
            "minhash": round(sw_sig.elapsed, 3),
            "lsh": round(sw_lsh.elapsed, 3),
            "union_find": round(sw_uf.elapsed, 3),
        },
    }
    ds_out.write_stats(stats)
    return stats
