"""数据集 IO：JSONL 流式读写、阶段统计与 token 估算。

每个 stage 的产物都是一个目录：

    work/demo/03_dedup_doc/
        docs.jsonl      # 每个文档一行
        stats.json      # 该阶段的统计（文档数、token 数、丢弃原因、耗时）

这样做的好处是每个阶段都能单独重跑，也能直接 diff 两次实验。
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Iterator

Doc = dict[str, Any]


class Dataset:
    """一个 stage 的输出目录。"""

    def __init__(self, root: str | Path, name: str = ""):
        self.root = Path(root)
        self.name = name

    @property
    def docs_path(self) -> Path:
        return self.root / "docs.jsonl"

    @property
    def stats_path(self) -> Path:
        return self.root / "stats.json"

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"

    def ensure(self) -> "Dataset":
        self.root.mkdir(parents=True, exist_ok=True)
        return self

    def iter_docs(self) -> Iterator[Doc]:
        yield from read_jsonl(self.docs_path)

    def write_docs(self, docs: Iterable[Doc]) -> int:
        self.ensure()
        return write_jsonl(self.docs_path, docs)

    def write_stats(self, stats: "StageStats") -> None:
        self.ensure()
        self.stats_path.write_text(
            json.dumps(stats.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def read_stats(self) -> dict[str, Any] | None:
        if not self.stats_path.exists():
            return None
        return json.loads(self.stats_path.read_text(encoding="utf-8"))

    def summary(self) -> str:
        st = self.read_stats() or {}
        return (
            f"{self.name or self.root.name}: "
            f"{st.get('docs_out', '?')} docs, "
            f"~{st.get('tokens_out', 0):,} tok"
        )


# --------------------------------------------------------------------------- #
# JSONL
# --------------------------------------------------------------------------- #
def _open_maybe_gz(path: Path, mode: str):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_jsonl(path: str | Path) -> Iterator[Doc]:
    path = Path(path)
    if not path.exists():
        return
    with _open_maybe_gz(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, docs: Iterable[Doc]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _open_maybe_gz(path, "w") as fh:
        for doc in docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
            n += 1
    return n


# --------------------------------------------------------------------------- #
# Token 估算
# --------------------------------------------------------------------------- #
def estimate_tokens(text: str) -> int:
    """粗估 token 数（~4 字符/token）。

    在分词器训练出来之前，流水线前几级都需要一个 token 口径来做配比和漏斗；
    一旦 BPE 就绪，``stage_mix``/``stage_pack`` 会改用真实计数。
    中文字符按 ~1.5 字符/token 更接近实际，所以这里分字符集估算。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk / 1.5 + other / 4))


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# 阶段统计
# --------------------------------------------------------------------------- #
@dataclass
class StageStats:
    """一个 stage 的留痕。漏斗报告完全由这些 stats 拼出来。"""

    stage: str
    docs_in: int = 0
    docs_out: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_s: float = 0.0
    # 丢弃原因 -> 次数（多标签，一个文档可能同时命中多条）
    dropped: dict[str, int] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def drop(self, reason: str, n: int = 1) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + n

    @property
    def retention(self) -> float:
        return self.docs_out / self.docs_in if self.docs_in else 0.0

    @property
    def token_retention(self) -> float:
        return self.tokens_out / self.tokens_in if self.tokens_in else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["retention"] = round(self.retention, 4)
        d["token_retention"] = round(self.token_retention, 4)
        return d


class Stopwatch:
    """``with Stopwatch() as sw:`` -> ``sw.elapsed``"""

    def __enter__(self) -> "Stopwatch":
        self._t0 = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self._t0


def find_stage_dir(work: str | Path, stage: str) -> Path | None:
    """在 work 目录里按阶段名找产物目录（目录名带序号前缀，别硬编码序号）。"""
    work = Path(work)
    if not work.exists():
        return None
    for d in sorted(work.glob(f"[0-9][0-9]_*_{stage}")):
        return d
    for d in sorted(work.glob(f"[0-9][0-9]_{stage}")):
        return d
    return None


def count_tokens(docs: Iterable[Doc]) -> int:
    return sum(estimate_tokens(d.get("text", "")) for d in docs)
