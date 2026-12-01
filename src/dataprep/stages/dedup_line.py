"""Stage 2c · 行级去重 —— 干掉模板行

PPT 第 12 页：两个不同主题的博客（"巧克力蛋糕"和"晨间拉伸"）共享同一批行 ——
导航、"We use cookies..."、版权声明。文档级去重抓不到它们，因为整篇的
Jaccard 相似度并不高。

Llama 3 的做法：语料切成 30M 文档一个桶，桶内统计"完全相同的行"出现次数，
出现 > 6 次的行整行删掉。

两个工程细节：

1. **为什么要分桶**：全局精确计数需要把全语料的每一行放进一个巨大的哈希表。
   分桶后每桶独立可并行，代价是跨桶的模板行抓不到（可接受的近似）。
2. **删行之后可能空掉**：一篇文档如果被删得只剩两行，它本身已经没有信息量，
   直接丢弃比送进训练更好。
"""

from __future__ import annotations

from collections import Counter

from ..config import Config
from ..io import Dataset, Doc, StageStats, Stopwatch, estimate_tokens

# 太短的行（"Home"、"OK"）统计出来噪声大，且删掉也省不了多少 token
def _lines(text: str, min_chars: int) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if len(ln.strip()) >= min_chars]


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.dedup_line
    stats = StageStats(stage="dedup_line")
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

    bucket_size = int(conf.bucket_size)
    max_occ = int(conf.max_line_occurrences)
    min_lines = int(conf.get("min_lines", 1))
    min_chars_left = int(conf.get("min_chars_left", 200))
    min_chars = int(conf.min_line_chars)

    out: list[Doc] = []
    lines_removed = 0
    docs_touched = 0

    with Stopwatch() as sw:
        for start in range(0, len(docs), bucket_size):
            bucket = docs[start:start + bucket_size]
            # 桶内精确行计数（MapReduce 的一个 reducer）
            counter: Counter[str] = Counter()
            for d in bucket:
                counter.update(_lines(d["text"], min_chars))

            # > max_occ 的行视为模板行
            template = {ln for ln, c in counter.items() if c > max_occ}
            if not template:
                out.extend(bucket)
                continue

            for d in bucket:
                raw_lines = d["text"].split("\n")
                kept = [
                    ln for ln in raw_lines
                    if ln.strip() not in template
                ]
                removed_here = len(raw_lines) - len(kept)
                if not removed_here:
                    # 一行模板都没删，说明这篇本来就没有模板问题 ——
                    # 不能因为它是"单段短文"就丢掉
                    out.append(d)
                    continue

                docs_touched += 1
                lines_removed += removed_here
                non_empty = [ln for ln in kept if ln.strip()]
                # 删完之后既没有行数也没有内容量，才判定这篇被模板占满了。
                # 只用"行数"会把单段短文和正常的多段文章混为一谈。
                if len(non_empty) < min_lines or sum(len(x) for x in non_empty) < min_chars_left:
                    stats.drop("line_dedup_too_short")
                    continue
                nd = dict(d)
                nd["text"] = "\n".join(non_empty)
                nd["meta"] = {**(nd.get("meta") or {}), "lines_removed": removed_here}
                out.append(nd)

    ds_out.write_docs(out)
    stats.docs_out = len(out)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in out)
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "bucket_size": bucket_size,
        "max_line_occurrences": max_occ,
        "buckets": (len(docs) + bucket_size - 1) // bucket_size,
        "lines_removed": lines_removed,
        "docs_touched": docs_touched,
        "avg_lines_removed": round(lines_removed / docs_touched, 2) if docs_touched else 0.0,
    }
    ds_out.write_stats(stats)
    return stats
