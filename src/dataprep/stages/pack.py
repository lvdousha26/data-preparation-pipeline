"""Stage 8 · 打包与格式 —— 装箱、FIM、文档边界

PPT 第 28–29 页。

**Best-fit bin packing**（第 28 页）
    文档长度差异极大，GPU 又要求 batch 形状整齐。最朴素的做法是把每篇都
    padding 到 seq_len —— 短文档占多数时，一半以上的算力都花在 pad 上。
    DeepSeek 用 best-fit 装箱把多篇短文拼进同一个 4K/8K 窗口，把浪费压到几个百分点。

**FIM**（第 29 页）
    代码训练里 10% 的 token 做 fill-in-the-middle 重排：
        AAAA BBBB CCCC  ->  <fim_begin> AAAA <fim_hole> CCCC <fim_end> BBBB <eos>
    让模型学会"看着上下文补中间那段"，对补全/编辑类能力收益明显，
    且不损害标准的 next-token 预测。

**文档边界**（第 28 页隐含）
    多篇文档拼进一个序列后，注意力不应该跨文档。manifest 里记下每个
    segment 的 [start, end)，训练时据此做 block-diagonal mask。
"""

from __future__ import annotations

import bisect
import json
import random
from pathlib import Path

import numpy as np

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens
from .tokenizer import BPETokenizer, SPECIAL_TOKENS


def apply_fim(ids: list[int], rng: random.Random, eot: int,
              fim_begin: int, fim_hole: int, fim_end: int,
              min_len: int = 20) -> list[int]:
    """按 PPT 第 29 页的顺序重排：prefix / hole / suffix / middle。"""
    n = len(ids)
    if n < min_len:
        return ids + [eot]
    # 三段长度都至少留一点，避免退化成普通序列
    p = rng.randint(1, max(1, int(n * 0.5)))
    s = rng.randint(1, max(1, int(n * 0.3)))
    if p + s >= n:
        s = max(1, n - p - 1)
    prefix, middle, suffix = ids[:p], ids[p:p + s], ids[p + s:]
    return [fim_begin] + prefix + [fim_hole] + suffix + [fim_end] + middle + [eot]


def best_fit_pack(segments: list[tuple[str, int]], capacity: int
                  ) -> list[list[tuple[str, int]]]:
    """Best-Fit Decreasing：长的先放，放进"放得下且剩余最小"的箱子。

    segments: [(doc_id, length)]
    返回: 每个箱子里的 segments（顺序即拼接顺序）
    """
    bins: list[list[tuple[str, int]]] = []
    # (remaining, bin_idx) 按 remaining 有序，便于二分找 best fit
    free: list[tuple[int, int]] = []

    for seg in sorted(segments, key=lambda x: (-x[1], x[0])):
        doc_id, length = seg
        if length > capacity:
            # 理论上不会发生（前面已按 seq_len 切过），保险起见单开一箱
            bins.append([seg])
            free.append((capacity - length, len(bins) - 1))
            continue
        pos = bisect.bisect_left(free, (length, -1))
        if pos == len(free):
            bins.append([seg])
            free.append((capacity - length, len(bins) - 1))
        else:
            remaining, bidx = free.pop(pos)
            bins[bidx].append(seg)
            free.insert(bisect.bisect_left(free, (remaining - length, bidx)),
                        (remaining - length, bidx))
    return bins


def split_overlong(ids: list[int], seq_len: int, policy: str, eot: int
                   ) -> list[list[int]]:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if len(ids) <= seq_len:
        return [ids]
    if policy == "drop":
        return []
    if policy == "truncate":
        return [ids[:seq_len]]
    # split
    chunks = [ids[i:i + seq_len] for i in range(0, len(ids), seq_len)]
    # 只丢弃过短的尾块，窗口小于 16 时也要保留完整块。
    if len(chunks[-1]) < min(seq_len, max(16, seq_len // 32)):
        chunks.pop()
    return chunks


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.pack
    stats = StageStats(stage="pack")
    docs = list(ds_in.iter_docs())
    stats.docs_in = len(docs)
    stats.tokens_in = sum(estimate_tokens(d.get("text", "")) for d in docs)

    tok_path = ds_in.root / "bpe.json"
    if not tok_path.exists():
        raise FileNotFoundError(
            f"找不到分词器 {tok_path}，请先跑 tokenizer 阶段"
        )
    tok = BPETokenizer.load(tok_path)
    if not docs:
        ds_out.write_docs([])
        stats.details = {"skipped": "上游没有剩下任何文档"}
        ds_out.write_stats(stats)
        return stats
    seq_len = int(conf.seq_len)
    policy = conf.get("overlong", "split")
    fim_rate = float(conf.get("fim_rate", 0.0))
    rng = random.Random(int(cfg.seed))

    eot = tok.special_tokens["<|endoftext|>"]
    fim_b = tok.special_tokens["<|fim_begin|>"]
    fim_h = tok.special_tokens["<|fim_hole|>"]
    fim_e = tok.special_tokens["<|fim_end|>"]

    segments: list[tuple[str, str, int, list[int]]] = []  # (seg_id, doc_id, len, ids)
    fim_applied = 0
    dropped_overlong = 0
    seg_counter = 0

    with Stopwatch() as sw:
        for d in docs:
            ids = tok.encode(d["text"])
            if not ids:
                continue
            cat = (d.get("meta") or {}).get("mix_category")
            if fim_rate > 0 and cat == "code" and rng.random() < fim_rate:
                ids = apply_fim(ids, rng, eot, fim_b, fim_h, fim_e)
                fim_applied += 1
            else:
                ids = ids + [eot]

            chunks = split_overlong(ids, seq_len, policy, eot)
            if not chunks:
                dropped_overlong += 1
                stats.drop("overlong_dropped")
                continue
            for ch in chunks:
                # segment id 必须全局唯一：mix 阶段上采样会让同一个 doc_id 出现多次，
                # 而 FIM 会让每份副本长度不同
                segments.append((f"s{seg_counter:08d}", d["id"], len(ch), ch))
                seg_counter += 1

        # 装箱
        packs = best_fit_pack([(sid, ln) for sid, _, ln, _ in segments], seq_len)
        by_seg = {sid: (ln, ids) for sid, _, ln, ids in segments}
        doc_of = {sid: doc_id for sid, doc_id, _, _ in segments}

        n_bins = len(packs)
        arr = np.zeros((n_bins, seq_len), dtype=np.int32)
        pad_id = tok.special_tokens["<|pad|>"]
        arr.fill(pad_id)
        manifest = []
        real_tokens = 0
        for bi, bin_segs in enumerate(packs):
            cur = 0
            spans = []
            for sid, ln in bin_segs:
                _, ids = by_seg[sid]
                arr[bi, cur:cur + ln] = ids
                spans.append({"doc": doc_of[sid], "segment": sid,
                              "start": cur, "end": cur + ln})
                cur += ln
                real_tokens += ln
            manifest.append({"seq": bi, "used": cur, "spans": spans})

    out_root = ds_out.ensure().root
    np.save(out_root / "packed.npy", arr)
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    capacity = n_bins * seq_len
    naive_segments = len(segments)
    naive_capacity = naive_segments * seq_len

    ds_out.write_docs(docs)
    stats.docs_out = len(docs)
    stats.tokens_out = real_tokens
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "seq_len": seq_len,
        "overlong_policy": policy,
        "segments": naive_segments,
        "sequences": n_bins,
        "real_tokens": real_tokens,
        "capacity_tokens": capacity,
        "pad_waste": round(1 - real_tokens / capacity, 4) if capacity else 0.0,
        "naive_pad_waste": round(1 - real_tokens / naive_capacity, 4)
        if naive_capacity else 0.0,
        "tokens_saved_vs_naive": naive_capacity - capacity,
        "fim_rate": fim_rate,
        "fim_applied": fim_applied,
        "overlong_dropped": dropped_overlong,
        "reset_attention": bool(conf.get("reset_attention", True)),
        "artifact": {
            "tokens": str(out_root / "packed.npy"),
            "manifest": str(out_root / "manifest.json"),
            "dtype": "int32",
        },
        "preview_decoded": [
            tok.decode(arr[0, :min(60, seq_len)].tolist())
        ] if n_bins else [],
    }
    ds_out.write_stats(stats)
    return stats
