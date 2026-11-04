"""Pipeline 编排器。

顺序照 PPT 第 3 页那张图：

    Raw Web -> Text Extract -> Dedup -> Heuristic Filters -> Model Filters
            -> Data Mix -> Tokenizer -> Pack & Format -> Ready to train

每一级把上一级的输出目录当输入，产物落在 ``work/<project>/NN_<stage>/``。
这样：

* 任何一级都可以单独重跑（``dataprep run --from dedup_doc``）
* 两次实验之间可以直接 diff 某一级的 ``docs.jsonl``
* 漏斗报告不需要额外记账 —— 每级的 ``stats.json`` 就是账本
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Callable

from .config import Config
from .io import Dataset, StageStats
from .stages import (
    decontaminate,
    dedup_doc,
    dedup_line,
    dedup_url,
    extract,
    heuristics,
    langid,
    mix,
    model_filter,
    pack,
    schedule,
    tokenizer,
)

STAGES: list[tuple[str, Callable[[Config, Dataset, Dataset], StageStats]]] = [
    ("extract", extract.run),
    ("dedup_url", dedup_url.run),
    ("dedup_doc", dedup_doc.run),
    ("dedup_line", dedup_line.run),
    # 语言识别被提到启发式之前：启发式阈值全是按英文调的，见 stages/langid.py
    ("langid", langid.run),
    ("heuristics", heuristics.run),
    ("decontaminate", decontaminate.run),
    ("model_filter", model_filter.run),
    ("mix", mix.run),
    ("tokenizer", tokenizer.run),
    ("pack", pack.run),
    ("schedule", schedule.run),
]

STAGE_NAMES = [name for name, _ in STAGES]


def stage_dir(work: Path, index: int, name: str) -> Path:
    return work / f"{index:02d}_{name}"


def run_pipeline(cfg: Config, verbose: bool = True, clean: bool = False,
                 stop_after: str | None = None,
                 start_from: str | None = None) -> list[StageStats]:
    work = cfg.path_for("work")
    if clean and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    # 记录配置快照 —— 实验可复现的第一要件
    (work / "config.snapshot.json").write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (work / "config.source.yaml").write_text(
        cfg.path.read_text(encoding="utf-8") if cfg.path and cfg.path.exists() else "# defaults\n",
        encoding="utf-8",
    )

    stats_list: list[StageStats] = []
    prev = Dataset(cfg.path_for("raw"), "raw")
    started_from = start_from is None

    for i, (name, fn) in enumerate(STAGES, start=1):
        out = Dataset(stage_dir(work, i, name), name)

        if start_from and not started_from:
            if name == start_from:
                started_from = True
            else:
                # 复用已有产物
                if out.stats_path.exists():
                    st = out.read_stats() or {}
                    prev = out
                    if verbose:
                        print(f"[{i}/{len(STAGES)}] {name:<14} 复用已有产物 "
                              f"({st.get('docs_out', '?')} docs)")
                    continue
                raise FileNotFoundError(
                    f"--from {start_from} 需要 {out.root} 里已有产物"
                )

        if verbose:
            print(f"[{i}/{len(STAGES)}] {name:<14} ...", end="", flush=True)
        t0 = time.perf_counter()
        st = fn(cfg, prev, out)
        stats_list.append(st)
        if verbose:
            print(
                f"\r[{i}/{len(STAGES)}] {name:<14} "
                f"{st.docs_in:>6,} -> {st.docs_out:>6,} docs "
                f"({st.retention:6.1%})  "
                f"{st.tokens_out:>10,} tok  "
                f"{time.perf_counter() - t0:5.1f}s"
            )
        prev = out
        if stop_after and name == stop_after:
            break

    (work / "run.json").write_text(json.dumps({
        "project": cfg.get("project"),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stages": [s.to_dict() for s in stats_list],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats_list


def print_funnel(stats_list: list[StageStats]) -> None:
    """终端里的一张漏斗表 —— 跑完当场就能看出哪一级砍得最多。"""
    if not stats_list:
        print("没有运行任何阶段")
        return
    print()
    header = f"{'stage':<18}{'docs in':>9}{'docs out':>10}{'keep':>8}{'tokens out':>14}"
    print(header)
    print("-" * len(header))
    for s in stats_list:
        print(f"{s.stage:<18}{s.docs_in:>9,}{s.docs_out:>10,}"
              f"{s.retention:>7.1%}{s.tokens_out:>14,}")
    total_in = stats_list[0].docs_in
    total_out = stats_list[-1].docs_out
    print("-" * len(header))
    print(f"{'TOTAL':<18}{total_in:>9,}{total_out:>10,}"
          f"{total_out / total_in if total_in else 0:>7.1%}"
          f"{stats_list[-1].tokens_out:>14,}")
