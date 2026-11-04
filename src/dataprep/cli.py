"""命令行入口：``dataprep <command>``。

    dataprep gen-sample --out data/sample          # 造一份带各种脏数据的语料
    dataprep run --config configs/demo.yaml --clean # 跑完整流水线
    dataprep report --work work/demo --out reports  # 出漏斗报告
    dataprep ablate --config configs/demo.yaml      # 启发式规则 leave-one-out 消融
    dataprep bpe --config configs/demo.yaml         # 只看分词器训练与合并表
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .io import Dataset, find_stage_dir, read_jsonl
from .pipeline import STAGE_NAMES, print_funnel, run_pipeline
from .report import build_report


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", "-c", default="configs/demo.yaml", help="YAML 配置路径")
    p.add_argument("--set", "-s", action="append", default=[], metavar="K=V",
                   help="覆盖单个配置项，可重复，例如 -s dedup_doc.bands=20")


def cmd_gen_sample(args: argparse.Namespace) -> int:
    from .synth import generate

    summary = generate(args.out, n_clean=args.n_clean, seed=args.seed)
    print(f"已生成 {summary['raw_docs']:,} 篇原始文档 -> {args.out}")
    for k, v in sorted(summary["by_tag"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<14} {v:>5}")
    print(f"  基准集: {summary['benchmarks']}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config).with_overrides(args.set)
    if args.budget:
        cfg = cfg.with_overrides([f"mix.target_tokens={args.budget}"])
    stats = run_pipeline(cfg, verbose=not args.quiet, clean=args.clean,
                         stop_after=args.to, start_from=args.start_from)
    print_funnel(stats)

    if args.report:
        paths = build_report(cfg.path_for("work"), args.out or "reports",
                             project=str(cfg.get("project")))
        print()
        for k, v in paths.items():
            print(f"报告({k}): {v}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    paths = build_report(args.work, args.out, project="")
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    """启发式规则的 leave-one-out 消融 —— 对应 PPT 第 14 页 C4 消融那张表。"""
    from .stages.heuristics import (active_rules, compute_features, evaluate,
                                    make_thresholds)

    cfg = load_config(args.config).with_overrides(args.set)
    work = Path(args.work or cfg.path_for("work"))
    stage_dir = find_stage_dir(work, "dedup_line")
    src = (stage_dir / "docs.jsonl") if stage_dir else None
    if not src or not src.exists():
        print(f"找不到 {work}/*_dedup_line/docs.jsonl，请先跑 `dataprep run --to dedup_line`",
              file=sys.stderr)
        return 2

    docs = list(read_jsonl(src))
    rules = active_rules(cfg)
    th = make_thresholds(cfg)
    print(f"语料 {len(docs):,} 篇，规则 {len(rules)} 条\n")

    hits: list[set[str]] = []
    feats_all = []
    for d in docs:
        f = compute_features(d["text"])
        feats_all.append(f)
        hits.append(set(evaluate(f, th, rules)))

    base_pass = [i for i, h in enumerate(hits) if not h]
    print(f"当前通过: {len(base_pass):,} / {len(docs):,} "
          f"({len(base_pass) / len(docs):.1%})\n")

    rows = []
    for r in rules:
        extra = [i for i, h in enumerate(hits) if h and h <= {r.name}]
        if not extra:
            rows.append((r.name, 0, 0.0, 0.0, 0.0))
            continue
        avg_words = sum(feats_all[i].get("n_words", 0) for i in extra) / len(extra)
        avg_pp = sum(feats_all[i].get("terminal_punct_fraction", 0) for i in extra) / len(extra)
        avg_dup = sum(feats_all[i].get("max_dup_ngram_span", 0) for i in extra) / len(extra)
        rows.append((r.name, len(extra), avg_words, avg_pp, avg_dup))

    rows.sort(key=lambda x: -x[1])
    print(f"{'rule':<32}{'extra admitted':>15}{'avg words':>11}"
          f"{'term.punct':>12}{'dup span':>10}")
    print("-" * 80)
    for name, n, w, pp, dup in rows:
        print(f"{name:<32}{n:>15,}{w:>11.1f}{pp:>12.3f}{dup:>10.3f}")
    print("\n'extra admitted' = 只违反这一条规则、其余全过的文档数。")
    print("如果这条规则放进来一堆终端标点极少、重复大段很多的文档，说明它确实在干活。")
    return 0


def cmd_bpe(args: argparse.Namespace) -> int:
    from .stages.tokenizer import BPETokenizer, train_worked_example

    if args.worked_example:
        tok = train_worked_example()
        print("PPT 第 25–26 页的合并序列：")
        for i, (a, b) in enumerate(tok.merges, 1):
            print(f"  {i}. ({a!r}, {b!r}) -> {a + b!r}")
        for s in (" low", " lowest", " newer", " wider"):
            print(f"  encode({s!r}) = {tok.encode(s)} -> {[tok.vocab[i] for i in tok.encode(s)]}")
        return 0

    cfg = load_config(args.config).with_overrides(args.set)
    work = Path(args.work or cfg.path_for("work"))
    stage_dir = find_stage_dir(work, "mix")
    src = (stage_dir / "docs.jsonl") if stage_dir else None
    docs = list(read_jsonl(src))[: int(cfg.tokenizer.get("train_docs", 2000))] if src else []
    if not docs:
        print(f"{src} 为空，请先跑 pipeline", file=sys.stderr)
        return 2
    tok = BPETokenizer(space_mark=cfg.tokenizer.get("space_mark", "\u2581"))
    tok.train([d["text"] for d in docs], vocab_size=int(cfg.tokenizer.vocab_size),
              min_frequency=int(cfg.tokenizer.get("min_frequency", 2)), verbose=True)
    print(f"\n词表 {tok.vocab_size:,}，合并 {len(tok.merges):,}")
    print("前 20 次合并：")
    for i, (a, b) in enumerate(tok.merges[:20], 1):
        print(f"  {i:>3}. {a!r} + {b!r} -> {a + b!r}")
    if args.text:
        ids = tok.encode(args.text)
        print(f"\nencode({args.text!r}) = {ids}")
        print(f"decode -> {tok.decode(ids)!r}")
    return 0


def cmd_stages(args: argparse.Namespace) -> int:
    for i, name in enumerate(STAGE_NAMES, 1):
        print(f"{i:>2}. {name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dataprep",
        description="LLM 预训练数据准备流水线（参考 Stanford CS246 guest lecture 实现）",
    )
    p.add_argument("--version", action="version", version=f"dataprep {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("gen-sample", help="生成合成语料与基准集")
    g.add_argument("--out", default="data/sample")
    g.add_argument("--n-clean", type=int, default=1200)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=cmd_gen_sample)

    r = sub.add_parser("run", help="跑完整流水线")
    _add_common(r)
    r.add_argument("--clean", action="store_true", help="先清空 work 目录")
    r.add_argument("--from", dest="start_from", choices=STAGE_NAMES, default=None,
                   help="从某一级开始（复用之前的产物）")
    r.add_argument("--to", dest="to", choices=STAGE_NAMES, default=None,
                   help="跑到某一级就停")
    r.add_argument("--budget", type=int, default=0, help="混料目标 token 数")
    r.add_argument("--report", action="store_true", help="跑完顺便出报告")
    r.add_argument("--out", default="reports", help="报告输出目录")
    r.add_argument("--quiet", "-q", action="store_true")
    r.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="从已有产物生成漏斗报告")
    rep.add_argument("--work", default="work/demo")
    rep.add_argument("--out", default="reports")
    rep.set_defaults(func=cmd_report)

    a = sub.add_parser("ablate", help="启发式规则 leave-one-out 消融")
    _add_common(a)
    a.add_argument("--work", default=None)
    a.set_defaults(func=cmd_ablate)

    b = sub.add_parser("bpe", help="训练/查看 BPE 分词器")
    _add_common(b)
    b.add_argument("--work", default=None)
    b.add_argument("--text", default="", help="给一段文本做 encode/decode 演示")
    b.add_argument("--worked-example", action="store_true",
                   help="复现 PPT 第 25–26 页的合并序列")
    b.set_defaults(func=cmd_bpe)

    s = sub.add_parser("stages", help="列出流水线各阶段")
    s.set_defaults(func=cmd_stages)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
