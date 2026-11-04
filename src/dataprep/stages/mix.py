"""Stage 6 · 数据配比 —— 拿 token 预算去换下游指标

PPT 第 21 页的四组真实配比：

    Llama 3        15T    web 50% / math 25% / code 17% / multi 8%
    Qwen2.5-Coder  5.2T   code 70% / text 20% / math 10%   (专才)
    Qwen3          36T    119 种语言 + 领域特化
    DeepSeek       14.8T  对欠采样领域做上采样

关键认知：这些比例**不是拍脑袋**，是拿小模型跑 scaling law 实验扫出来的。
工程上这一级要解决的是：给定额度、给定各类别现有 token 量，怎么凑出来。

三种情况都要处理：
1. 某类不够 -> 上采样（重复）或调低比例
2. 某类过多 -> 按质量分降序截断
3. 全都不够 -> 按实际总量缩放，并明确报告缺口（这是最常见的现实）
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens

_CODE_HINT = re.compile(
    r"(^|\n)\s*(def |class |import |from \w+ import|function |const |var |let |"
    r"public |private |#include|package |fn |func |SELECT |CREATE TABLE|```)",
    re.M,
)
_MATH_HINT = re.compile(
    r"(\\frac|\\sum|\\int|\\alpha|\\beta|\\theta|\$\$|\\begin\{|"
    r"\btheorem\b|\blemma\b|\bproof\b|\\mathcal)",
    re.I,
)


def categorize(doc: dict) -> str:
    """把文档分到 4 个预算桶里。生产环境这里是 fastText 主题分类器。"""
    meta = doc.get("meta") or {}
    if meta.get("category"):
        return meta["category"]
    if meta.get("lang") and meta["lang"] != "en":
        return "multi"
    text = doc.get("text", "")
    code_hits = len(_CODE_HINT.findall(text))
    math_hits = len(_MATH_HINT.findall(text))
    if code_hits >= 3 and code_hits > math_hits:
        return "code"
    if math_hits >= 2:
        return "math"
    return "web"


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.mix
    stats = StageStats(stage="mix")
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

    ratios: dict[str, float] = dict(conf.get("ratios") or {})
    total_ratio = sum(ratios.values()) or 1.0
    ratios = {k: v / total_ratio for k, v in ratios.items()}

    with Stopwatch() as sw:
        by_cat: dict[str, list[tuple[int, dict]]] = defaultdict(list)
        for d in docs:
            cat = categorize(d)
            d.setdefault("meta", {})
            d["meta"] = {**d["meta"], "mix_category": cat}
            ntok = estimate_tokens(d["text"])
            by_cat[cat].append((ntok, d))

        available = {cat: sum(t for t, _ in items) for cat, items in by_cat.items()}
        total_available = sum(available.values())

        target = int(conf.get("target_tokens") or 0) or total_available
        upsample = bool(conf.get("upsample", True))

        # 每类目标 token
        planned = {cat: int(target * r) for cat, r in ratios.items()}
        # 不在 ratios 里的类别（例如没配 multi 但语料里有）也要交代
        for cat in available:
            planned.setdefault(cat, 0)

        out: list[dict] = []
        table: dict[str, dict] = {}
        for cat, need in planned.items():
            items = by_cat.get(cat, [])
            if not items:
                table[cat] = {
                    "ratio": round(ratios.get(cat, 0.0), 4),
                    "available_tokens": 0,
                    "target_tokens": need,
                    "actual_tokens": 0,
                    "repeat": 0.0,
                    "shortfall": need,
                }
                continue

            # 质量优先：分数高的先进
            items.sort(key=lambda x: (
                -float((x[1].get("meta") or {}).get("quality_score", 0.0)),
                x[1]["id"],
            ))

            got = 0
            repeat = 1
            max_repeat = float(conf.get("max_repeat", 2.0) or 2.0)
            hard_cap = int(available[cat] * max_repeat)
            while got < need and got < hard_cap:
                progressed = False
                for ntok, d in items:
                    if got >= need or got >= hard_cap:
                        break
                    nd = dict(d)
                    nd["meta"] = {**(d.get("meta") or {}), "repeat": repeat,
                                  "planned_tokens": ntok}
                    out.append(nd)
                    got += ntok
                    progressed = True
                if not progressed or not upsample:
                    break
                repeat += 1
                if need <= 0:
                    break

            table[cat] = {
                "ratio": round(ratios.get(cat, 0.0), 4),
                "available_tokens": available.get(cat, 0),
                "target_tokens": need,
                "actual_tokens": got,
                "repeat": round(got / available[cat], 3) if available.get(cat) else 0.0,
                "shortfall": max(0, need - got),
            }

    # 保证输出稳定顺序
    out.sort(key=lambda d: (d["meta"].get("mix_category", ""), d["id"]))
    ds_out.write_docs(out)

    stats.docs_out = len(out)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in out)
    stats.elapsed_s = round(sw.elapsed, 3)
    actual_total = sum(v["actual_tokens"] for v in table.values())
    stats.details = {
        "target_tokens": target,
        "available_tokens": total_available,
        "planned_tokens": sum(planned.values()),
        "actual_tokens": actual_total,
        "fill_rate": round(actual_total / target, 4) if target else 0.0,
        "upsample": upsample,
        "max_repeat": float(conf.get("max_repeat", 2.0) or 2.0),
        "table": table,
        "docs_by_category": dict(Counter(
            d["meta"]["mix_category"] for d in out
        )),
    }
    ds_out.write_stats(stats)
    return stats
