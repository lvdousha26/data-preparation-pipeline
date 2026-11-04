"""漏斗报告 —— 把 11 级 stats.json 拼成一份能贴进周报的东西。

输出：
    reports/funnel.md     主报告（漏斗表 + 每级关键指标 + 丢弃原因）
    reports/funnel.png    留存量条形图（需要 matplotlib）
"""

from __future__ import annotations

import json
from pathlib import Path

STAGE_LABELS = {
    "extract": "文本抽取 (WARC→text)",
    "dedup_url": "URL 级去重",
    "dedup_doc": "文档级去重 (MinHash+LSH)",
    "dedup_line": "行级去重",
    "langid": "语言识别 (fastText 档)",
    "heuristics": "启发式过滤 (Gopher/C4/Llama3)",
    "heuristics_filter": "启发式过滤 (Gopher/C4/Llama3)",
    "decontaminate": "基准去污染",
    "model_filter": "质量蒸馏 (教师→学生)",
    "mix": "数据配比",
    "tokenizer": "BPE 分词器",
    "pack": "打包 (Best-fit + FIM)",
    "schedule": "分阶段/退火方案",
}


def load_runs(work: str | Path) -> list[dict]:
    work = Path(work)
    runs = []
    for d in sorted(work.glob("[0-9][0-9]_*")):
        sp = d / "stats.json"
        if not sp.exists():
            continue
        st = json.loads(sp.read_text(encoding="utf-8"))
        st["_dir"] = d.name
        runs.append(st)
    return runs


# 图表里只用 ASCII 标签：matplotlib 默认字体没有中文字形，硬画会变成方框
STAGE_LABELS_EN = {
    "extract": "1 extract",
    "dedup_url": "2 dedup url",
    "dedup_doc": "3 dedup doc (MinHash)",
    "dedup_line": "4 dedup line",
    "langid": "5 langid",
    "heuristics": "6 heuristics",
    "heuristics_filter": "6 heuristics",
    "decontaminate": "7 decontaminate",
    "model_filter": "8 quality distill",
    "mix": "9 mix",
    "tokenizer": "10 tokenizer",
    "pack": "11 pack",
    "schedule": "12 schedule",
}


def _fmt(n) -> str:
    if isinstance(n, float):
        return f"{n:,.3f}"
    if isinstance(n, int):
        return f"{n:,}"
    return str(n)


def build_markdown(runs: list[dict], project: str = "") -> str:
    lines: list[str] = []
    lines.append(f"# 数据准备漏斗报告{(' · ' + project) if project else ''}")
    lines.append("")
    if not runs:
        lines.append("_没有找到任何阶段产物_")
        return "\n".join(lines) + "\n"

    first = runs[0]
    last = runs[-1]
    lines.append(
        f"抓取 **{first['docs_in']:,}** 篇 / 最终 **{last['docs_out']:,}** 篇，"
        f"文档留存 **{last['docs_out'] / first['docs_in']:.1%}**；"
        f"token **{first['tokens_out']:,} → {last['tokens_out']:,}**"
        f"（抽取后口径）。"
    )
    lines.append("")

    # ---------------- 漏斗总表 ----------------
    lines.append("## 1. 逐级漏斗")
    lines.append("")
    lines.append("| # | 阶段 | docs in | docs out | 留存 | tokens out | 耗时 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for i, st in enumerate(runs, 1):
        lines.append(
            f"| {i} | {STAGE_LABELS.get(st['stage'], st['stage'])} "
            f"| {st['docs_in']:,} | {st['docs_out']:,} "
            f"| {st['retention']:.1%} | {st['tokens_out']:,} "
            f"| {st['elapsed_s']:.1f}s |"
        )
    lines.append("")

    # ---------------- 丢弃原因 ----------------
    lines.append("## 2. 每级砍掉了什么")
    lines.append("")
    for st in runs:
        dropped = {k: v for k, v in (st.get("dropped") or {}).items()
                   if v and k not in {"heuristic_any"}}
        if not dropped:
            continue
        total = sum(dropped.values())
        top = sorted(dropped.items(), key=lambda kv: -kv[1])[:8]
        lines.append(f"**{STAGE_LABELS.get(st['stage'], st['stage'])}** "
                     f"（共 {total:,} 次）")
        lines.append("")
        for k, v in top:
            lines.append(f"- `{k}` — {v:,}")
        lines.append("")

    # ---------------- 各级细节 ----------------
    lines.append("## 3. 关键指标")
    lines.append("")
    by_stage = {st["stage"]: st for st in runs}

    d = by_stage.get("dedup_doc")
    if d:
        det = d.get("details") or {}
        lines.append("### 文档级去重")
        lines.append("")
        cfgd = det.get("config", {})
        lines.append(
            f"- 配置：{cfgd.get('shingle_size')}-gram shingle，"
            f"{cfgd.get('num_hashes')} 个哈希，"
            f"{cfgd.get('bands')}×{cfgd.get('rows')} bands，"
            f"目标相似度 {cfgd.get('similarity_target')}"
        )
        lines.append(
            f"- 签名开销：{det.get('signature_bytes_per_doc')} B/文档，"
            f"本批共 {det.get('signature_storage_mb')} MB"
        )
        lines.append(
            f"- 候选对 {det.get('candidate_pairs'):,} → "
            f"重复簇 {det.get('clusters_duplicated'):,} 个，"
            f"最大簇 {det.get('largest_cluster')}"
        )
        mp = det.get("match_probability") or {}
        if mp:
            lines.append("- LSH 命中概率 P=1-(1-s^r)^b：" + "，".join(
                f"s={k} → {v:.0%}" for k, v in mp.items()))
        lines.append("")

    dl = by_stage.get("dedup_line")
    if dl:
        det2 = dl.get("details") or {}
        if not det2.get("skipped"):
            lines.append("### 行级去重")
            lines.append("")
            lines.append(
                f"- 桶大小 {det2.get('bucket_size'):,}，行出现 > "
                f"{det2.get('max_line_occurrences')} 次即删除"
            )
            lines.append(
                f"- 删除 {det2.get('lines_removed'):,} 行，影响 "
                f"{det2.get('docs_touched'):,} 篇（平均每篇 "
                f"{det2.get('avg_lines_removed')} 行）"
            )
            lines.append(
                "- 这一级通常**不减少文档数**，它减的是文档里的噪声 —— "
                "所以漏斗图上看起来是平的，但 token 数会掉。"
            )
            lines.append("")

    h = by_stage.get("heuristics") or by_stage.get("heuristics_filter")
    if h:
        det = h.get("details") or {}
        viol = det.get("violations_by_rule") or {}
        lines.append("### 启发式过滤命中排行")
        lines.append("")
        lines.append(f"启用 {det.get('rules_active')} 条规则（"
                     f"{det.get('rules_by_family')}）。")
        lines.append("")
        lines.append("| 规则 | 命中文档数 |")
        lines.append("|---|---:|")
        for k, v in sorted(viol.items(), key=lambda kv: -kv[1])[:12]:
            lines.append(f"| `{k}` | {v:,} |")
        lines.append("")

    li = by_stage.get("langid")
    if li:
        det = li.get("details") or {}
        if det and not det.get("skipped"):
            lines.append("### 语言识别")
            lines.append("")
            lines.append(f"- 判定分布：{det.get('languages')}")
            lines.append(f"- 保留 {det.get('keep')}（置信度 ≥ {det.get('min_confidence')}）")
            lines.append("")

    c = by_stage.get("decontaminate")
    if c:
        det = c.get("details") or {}
        if det and not det.get("skipped"):
            lines.append("### 基准去污染")
            lines.append("")
            lines.append(f"- {det.get('ngram')}-gram 精确重叠 + LCS 复核")
            for name, info in (det.get("benchmarks") or {}).items():
                lines.append(
                    f"- `{name}`：{info['items']} 题 / {info['ngrams']:,} 个 "
                    f"{det.get('ngram')}-gram，命中文档 {info['contaminated_docs']}"
                )
            lines.append("")

    m = by_stage.get("model_filter")
    if m:
        det = m.get("details") or {}
        if det.get("quality"):
            q = det["quality"]
            lines.append("### 质量蒸馏（教师 → 学生）")
            lines.append("")
            lines.append(
                f"- 教师标注 {q.get('labeled_docs'):,} 篇（teacher={q.get('teacher')}）"
            )
            lines.append(
                f"- 学生：hashing trick {q.get('student_dims'):,} 维 + 线性回归，"
                f"非零参数 {q.get('student_params_nonzero'):,}"
            )
            lines.append(
                f"- 留出集：与教师相关系数 **{q.get('spearman_like_corr')}**，"
                f"MAE {q.get('mae')}，±0.75 一致率 {q.get('agreement_within_0.75'):.1%}"
            )
            lines.append(
                f"- 全量分数分位：{q.get('score_quantiles')}，阈值 {q.get('threshold')}"
            )
            lines.append("")

    mx = by_stage.get("mix")
    if mx:
        det = mx.get("details") or {}
        if det.get("table"):
            lines.append("### 数据配比（token 预算）")
            lines.append("")
            lines.append("| 类别 | 目标比例 | 可得 | 目标 | 实得 | 放大倍数 |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for cat, row in det["table"].items():
                lines.append(
                    f"| {cat} | {row['ratio']:.0%} | {row['available_tokens']:,} "
                    f"| {row['target_tokens']:,} | {row['actual_tokens']:,} "
                    f"| {row['repeat']:.2f}× |"
                )
            lines.append("")
            lines.append(f"预算达成率 **{det.get('fill_rate', 0):.1%}**"
                         f"（目标 {det.get('target_tokens'):,} token）")
            lines.append("")

    tk = by_stage.get("tokenizer")
    if tk:
        det = tk.get("details") or {}
        lines.append("### BPE 分词器")
        lines.append("")
        lines.append(
            f"- 词表 {det.get('vocab_size'):,}，合并 {det.get('merges'):,} 次，"
            f"压缩 **{det.get('chars_per_token')} 字符/token**"
            f"（{det.get('bytes_per_token_utf8')} 字节/token）"
        )
        lines.append(f"- 往返解码一致：{det.get('roundtrip_ok')}")
        lines.append(f"- 前 12 次合并：{det.get('first_merges')}")
        lines.append("")

    pk = by_stage.get("pack")
    if pk:
        det = pk.get("details") or {}
        lines.append("### 打包")
        lines.append("")
        lines.append(
            f"- {det.get('segments'):,} 个 segment 装进 {det.get('sequences'):,} 条 "
            f"长度 {det.get('seq_len')} 的序列"
        )
        lines.append(
            f"- padding 浪费 **{det.get('pad_waste', 0):.2%}**，"
            f"朴素逐篇 padding 是 {det.get('naive_pad_waste', 0):.2%}"
            f"（少分配 {det.get('tokens_saved_vs_naive'):,} token）"
        )
        lines.append(f"- FIM 应用 {det.get('fim_applied')} 篇"
                     f"（rate={det.get('fim_rate')}）")
        lines.append("")

    sc = by_stage.get("schedule")
    if sc:
        det = sc.get("details") or {}
        stages = det.get("stages") or []
        if stages:
            lines.append("### 分阶段训练方案")
            lines.append("")
            lines.append("| 阶段 | token 预算 | seq_len | 配比 | 学习率 |")
            lines.append("|---|---:|---:|---|---|")
            for s in stages:
                ratios = ", ".join(f"{k} {v:.0%}" for k, v in (s.get("ratios") or {}).items())
                lines.append(f"| {s['name']} | {s['tokens']:,} | {s['seq_len']} "
                             f"| {ratios or '-'} | {s['lr']} |")
            lines.append("")

    return "\n".join(lines) + "\n"


def plot_funnel(runs: list[dict], out_png: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return None

    if not runs:
        return None
    labels = [STAGE_LABELS_EN.get(r["stage"], r["stage"]) for r in runs]
    docs_out = [r["docs_out"] for r in runs]
    ret = [r["retention"] * 100 for r in runs]

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(runs) + 1.6), dpi=140)
    y = list(range(len(runs)))

    ax = axes[0]
    ax.barh(y, docs_out, color="#4C78A8")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("documents remaining", fontsize=8)
    ax.set_title("Retained documents per stage", fontsize=9)
    ax.tick_params(labelsize=7)
    for yi, v in zip(y, docs_out):
        ax.text(v, yi, f" {v:,}", va="center", fontsize=6)

    ax = axes[1]
    ax.barh(y, ret, color="#F58518")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel("retention vs. previous stage (%)", fontsize=8)
    ax.set_title("Stage retention", fontsize=9)
    ax.tick_params(labelsize=7)
    for yi, v in zip(y, ret):
        ax.text(min(v + 1, 96), yi, f"{v:.0f}%", va="center", fontsize=6)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def build_report(work: str | Path, out_dir: str | Path, project: str = "") -> dict[str, Path]:
    work = Path(work)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(work)

    md_path = out_dir / "funnel.md"
    md_path.write_text(build_markdown(runs, project), encoding="utf-8")

    out: dict[str, Path] = {"markdown": md_path}
    png = plot_funnel(runs, out_dir / "funnel.png")
    if png:
        out["png"] = png
    return out
