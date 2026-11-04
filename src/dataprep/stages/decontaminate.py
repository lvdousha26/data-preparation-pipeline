"""Stage 4 · 基准去污染（Benchmark Decontamination）

PPT 第 17 页："How do you prove your model didn't just memorize the test set?"

训练语料是万亿 token，基准只有几千道题。如果 MMLU 的题目原封不动躺在
Common Crawl 里，那 90% 的分数可能是背出来的。本质上是一个**大规模集合求交**。

三种检测口径（都是工业界真在用的）：

1. **13-gram 精确重叠**（GPT-3 / Llama 2）—— 命中任意 13-gram 即污染
2. **8-gram 重叠**（Llama 3）—— 更严，n 按 Singh et al. 的经验取值
3. **n-gram + LCS**（Qwen 2/2.5）—— 最长公共子串 ≥ 13 token 且覆盖 ≥ 60%

这里 1/2 用 set 查找（O(1)），3 用 difflib 的最长匹配块近似 LCS。
只对通过了 13-gram 检查的文档跑 LCS，避免全量 O(n·m)。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens, read_jsonl

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def load_benchmarks(path: str | Path) -> dict[str, list[list[str]]]:
    """读取基准集目录。每个 ``*.jsonl`` 是一个 benchmark，每条一行。

    真实场景这里是 MMLU / GSM8K / HellaSwag / HumanEval ... 的题目原文。
    demo 用合成题目，保证同一套代码可以跑。
    """
    out: dict[str, list[list[str]]] = {}
    root = Path(path)
    if not root.exists():
        return out
    for f in sorted(root.glob("*.jsonl")):
        items = [line for line in read_jsonl(f)]
        toks = []
        for it in items:
            # 题目 + 选项 + 答案一起进 n-gram，答案泄漏同样致命
            parts = [it.get("question", ""), *it.get("choices", []), it.get("answer", "")]
            text = " ".join(p for p in parts if p)
            t = _tokens(text)
            if len(t) >= 8:
                toks.append(t)
        if toks:
            out[f.stem] = toks
    return out


def ngram_set(items: list[list[str]], n: int) -> set[tuple[str, ...]]:
    s: set[tuple[str, ...]] = set()
    for toks in items:
        for i in range(len(toks) - n + 1):
            s.add(tuple(toks[i:i + n]))
    return s


def build_index(benchmarks: dict[str, list[list[str]]], n: int
                ) -> dict[str, set[tuple[str, ...]]]:
    return {name: ngram_set(items, n) for name, items in benchmarks.items()}


def find_contamination(doc_tokens: list[str], index: dict[str, set[tuple[str, ...]]],
                       n: int) -> list[str]:
    """返回该文档命中的 benchmark 名列表。"""
    hits = []
    seen = set()
    for i in range(len(doc_tokens) - n + 1):
        gram = tuple(doc_tokens[i:i + n])
        if gram in seen:
            continue
        seen.add(gram)
        for name, grams in index.items():
            if gram in grams:
                hits.append(name)
                break
    return sorted(set(hits))


def lcs_hit(doc_tokens: list[str], bench_items: list[list[str]],
            min_len: int, coverage: float) -> tuple[int, float, int]:
    """Qwen 口径：最长公共子串 >= min_len 且覆盖 >= coverage。"""
    best_len, best_cov, best_idx = 0, 0.0, -1
    for idx, item in enumerate(bench_items):
        if not item:
            continue
        sm = SequenceMatcher(None, doc_tokens, item, autojunk=False)
        m = sm.find_longest_match(0, len(doc_tokens), 0, len(item))
        if m.size > best_len:
            best_len = m.size
            best_cov = m.size / len(item)
            best_idx = idx
    ok = best_len >= min_len and best_cov >= coverage
    return (best_len if ok else 0), best_cov, best_idx


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.decontamination
    stats = StageStats(stage="decontaminate")
    docs = list(ds_in.iter_docs())
    stats.docs_in = len(docs)
    stats.tokens_in = sum(estimate_tokens(d.get("text", "")) for d in docs)

    bench_dir = Path(cfg.path_for("raw")).parent / "benchmarks"
    benchmarks = load_benchmarks(bench_dir)

    if not conf.get("enabled", True) or not benchmarks:
        ds_out.write_docs(docs)
        stats.docs_out = len(docs)
        stats.tokens_out = stats.tokens_in
        stats.details = {"skipped": True, "benchmarks": list(benchmarks)}
        ds_out.write_stats(stats)
        return stats

    n = int(conf.ngram)
    index = build_index(benchmarks, n)
    keep_lcs = bool(conf.get("use_lcs", True))
    lcs_min = int(conf.get("lcs_min_tokens", 13))
    lcs_cov = float(conf.get("lcs_coverage", 0.60))

    hits_by_bench: dict[str, int] = {k: 0 for k in benchmarks}
    lcs_hits = 0
    kept = []

    with Stopwatch() as sw:
        for d in docs:
            toks = _tokens(d["text"])
            hits = find_contamination(toks, index, n)
            if hits:
                for h in hits:
                    hits_by_bench[h] = hits_by_bench.get(h, 0) + 1
                stats.drop("contaminated:" + hits[0])
                continue

            if keep_lcs:
                contaminated = False
                for name, items in benchmarks.items():
                    size, cov, idx = lcs_hit(toks[:4000], items, lcs_min, lcs_cov)
                    if size:
                        contaminated = True
                        hits_by_bench[name] = hits_by_bench.get(name, 0) + 1
                        lcs_hits += 1
                        break
                if contaminated:
                    stats.drop("contaminated_lcs")
                    continue

            kept.append(d)

    ds_out.write_docs(kept)
    stats.docs_out = len(kept)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in kept)
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "ngram": n,
        "lcs": {"enabled": keep_lcs, "min_tokens": lcs_min, "coverage": lcs_cov,
                "hits": lcs_hits},
        "benchmarks": {k: {"items": len(v), "ngrams": len(index[k]),
                           "contaminated_docs": hits_by_bench.get(k, 0)}
                       for k, v in benchmarks.items()},
        "total_contaminated": len(docs) - len(kept),
    }
    ds_out.write_stats(stats)
    return stats
