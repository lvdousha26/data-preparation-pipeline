"""Stage 9 · 分阶段训练与退火数据方案

PPT 第 30 页：

    Llama 3   short ctx (15T, 8K)  ->  long ctx (8K->128K)  ->  anneal (curated, LR->0)
    Qwen3     S1 General (30T, 4K) ->  S2 Reasoning (5T)    ->  S3 Long-ctx (4K->32K)

为什么分阶段：

* 注意力 O(n²)：先在短上下文上把通用知识学完，便宜得多
* 绝大部分知识根本不需要长上下文
* 长上下文扩展只占总训练量很小一部分
* 不同阶段的数据配比要变：后期 STEM/代码占比更高，退火阶段只用精选数据

这一级不训练模型，只产出一份**可被训练脚本直接消费的计划**：
每个阶段的 token 预算、序列长度、类别配比、学习率曲线，
以及退火阶段"精选子集"的文档清单。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens


def _stage_budget(stage: dict, total: int) -> int:
    if "tokens" in stage and isinstance(stage["tokens"], int) and stage["tokens"] > 1000:
        return int(stage["tokens"])
    frac = float(stage.get("tokens", 0.0))
    return int(total * frac)


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.schedule
    stats = StageStats(stage="schedule")
    docs = list(ds_in.iter_docs())
    stats.docs_in = len(docs)

    total_available = sum(estimate_tokens(d.get("text", "")) for d in docs)
    stats.tokens_in = total_available

    if not conf.get("enabled", True):
        ds_out.write_docs(docs)
        stats.docs_out = len(docs)
        stats.tokens_out = total_available
        stats.details = {"skipped": True}
        ds_out.write_stats(stats)
        return stats

    with Stopwatch() as sw:
        stages = conf.get("stages") or []
        # 预算基准：pack 阶段真实 token 数优先，否则用估算
        pack_stats = None
        for cand in ds_in.root.parent.glob("*/stats.json"):
            try:
                st = json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if st.get("stage") == "pack":
                pack_stats = st
        total = int((pack_stats or {}).get("tokens_out") or total_available)

        curated = sorted(
            docs,
            key=lambda d: (
                -float((d.get("meta") or {}).get("quality_score", 0.0)),
                d["id"],
            ),
        )
        # 退火阶段：取质量最高的前 20%
        n_curated = max(1, int(len(curated) * 0.2))
        curated_ids = [d["id"] for d in curated[:n_curated]]

        plan = []
        cumulative = 0
        for st in stages:
            budget = _stage_budget(st, total)
            cumulative += budget
            entry = {
                "name": st.get("name", f"stage_{len(plan)}"),
                "tokens": budget,
                "cumulative_tokens": cumulative,
                "seq_len": int(st.get("seq_len", 4096)),
                "ratios": st.get("ratios", {}),
                "curated_only": bool(st.get("curated_only", False)),
                "lr": (
                    "cosine -> 0"
                    if st.get("lr_decay_to_zero")
                    else "warmup 2k, constant then cosine"
                ),
                "notes": st.get("notes", ""),
            }
            if entry["curated_only"]:
                entry["docs_pool"] = len(curated_ids)
                entry["avg_quality"] = round(
                    sum(
                        float((d.get("meta") or {}).get("quality_score", 0.0))
                        for d in curated[:n_curated]
                    ) / n_curated, 3
                )
            plan.append(entry)

    out_dir = ds_out.ensure().root
    (out_dir / "schedule.json").write_text(
        json.dumps({"total_tokens": total, "stages": plan,
                    "curated_doc_ids": curated_ids},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    md = ["# 训练数据计划（stage schedule）", "",
          f"总量基准: **{total:,} tokens**", "",
          "| 阶段 | token 预算 | 累计 | seq_len | 配比 | 学习率 |",
          "|---|---:|---:|---:|---|---|"]
    for p in plan:
        mix_txt = ", ".join(f"{k} {v:.0%}" for k, v in (p["ratios"] or {}).items())
        md.append(
            f"| {p['name']} | {p['tokens']:,} | {p['cumulative_tokens']:,} | "
            f"{p['seq_len']} | {mix_txt or '-'} | {p['lr']} |"
        )
    md += ["", f"退火精选池: {len(curated_ids)} 篇（按 quality_score 取前 20%）"]
    (out_dir / "train_plan.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    ds_out.write_docs(docs)
    stats.docs_out = len(docs)
    stats.tokens_out = total_available
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "stages": plan,
        "total_tokens": total,
        "curated_docs": len(curated_ids),
        "artifacts": {
            "schedule": str(out_dir / "schedule.json"),
            "plan_md": str(out_dir / "train_plan.md"),
        },
    }
    ds_out.write_stats(stats)
    return stats
