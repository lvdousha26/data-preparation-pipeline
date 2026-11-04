"""语言识别 —— 流水线上的"最便宜的一道闸"

对应 PPT 第 18 页的 fastText 那一档（~1M 参数、纯 CPU、跑全量）。

**为什么放在启发式之前**（而不是像第 20 页的漏斗图那样放在后面）：

1. Gopher / C4 的所有阈值都是按英文调的。"平均词长"、"非字母词占比"、
   "行尾句号"这些量对西语/法语/中文根本不是同一个分布，先跑启发式只会误杀。
2. 成本上它比 18 条统计量更便宜 —— 第 20 页那张图本身的原则就是
   "cheap filters first"。

第 20 页之所以把 fastText 画在 heuristic 之后，是因为那张图假设只有一条
英文流水线；真要处理多语言，语言识别必须是第一道闸。这个顺序在本仓库里做了调整，
文档和报告里都会写明。
"""

from __future__ import annotations

from collections import Counter

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens
from .model_filter import LangID


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.model_filters.get("langid") or {}
    stats = StageStats(stage="langid")
    docs = list(ds_in.iter_docs())
    stats.docs_in = len(docs)
    stats.tokens_in = sum(estimate_tokens(d.get("text", "")) for d in docs)

    if not conf.get("enabled", True) or not docs:
        ds_out.write_docs(docs)
        stats.docs_out = len(docs)
        stats.tokens_out = stats.tokens_in
        stats.details = {"skipped": True}
        ds_out.write_stats(stats)
        return stats

    keep_langs = set(conf.get("keep") or ["en"])
    min_conf = float(conf.get("min_confidence", 0.5))

    with Stopwatch() as sw:
        lid = LangID()
        kept: list[dict] = []
        hist: Counter[str] = Counter()
        kept_hist: Counter[str] = Counter()
        for d in docs:
            lang, prob = lid.predict(d["text"])
            hist[lang] += 1
            if lang in keep_langs and prob >= min_conf:
                d["meta"] = {**(d.get("meta") or {}), "lang": lang,
                             "lang_conf": round(prob, 3)}
                kept.append(d)
                kept_hist[lang] += 1
            else:
                stats.drop(f"lang:{lang}")

    ds_out.write_docs(kept)
    stats.docs_out = len(kept)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in kept)
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "model": "char-trigram NB + script detection（fastText 档）",
        "keep": sorted(keep_langs),
        "min_confidence": min_conf,
        "languages": dict(hist.most_common()),
        "kept_by_language": dict(kept_hist.most_common()),
        "cost_note": "全量跑一遍，单篇微秒级，无 GPU",
    }
    ds_out.write_stats(stats)
    return stats
