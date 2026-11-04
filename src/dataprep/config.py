"""YAML 配置加载。

设计原则：配置即实验记录。每个 stage 只读自己那一段，缺省值集中在这里，
这样 ``configs/*.yaml`` 可以很薄，而 CLI 又能覆盖单个参数做消融。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


DEFAULTS: dict[str, Any] = {
    "project": "demo",
    "seed": 42,
    "paths": {
        "raw": "data/sample/raw",
        "work": "work/demo",
    },
    # ---------------- 1. 文本抽取 ----------------
    "extract": {
        # html | wet | trafilatura
        "backend": "html",
        "keep_alt_text": True,
        "min_chars": 0,
    },
    # ---------------- 2. 去重 ----------------
    "dedup_url": {
        "enabled": True,
        "strip_params": [
            "utm_source", "utm_medium", "utm_campaign", "utm_term",
            "utm_content", "fbclid", "gclid", "ref", "spm",
        ],
        # 同一 URL 多版本时保留哪一个：latest | first | longest
        "keep": "latest",
    },
    "dedup_doc": {
        "enabled": True,
        "shingle_size": 5,
        "num_hashes": 112,
        "bands": 14,
        "rows": 8,
        # FineWeb 直接信任 banding 结果；打开后会用精确 Jaccard 复核候选对
        "verify_jaccard": False,
        "jaccard_threshold": 0.75,
        # random | shortest | longest | first
        "keep": "random",
    },
    "dedup_line": {
        "enabled": True,
        # 生产环境是 30M 文档一个桶；demo 缩小到可跑
        "bucket_size": 1000,
        "max_line_occurrences": 6,
        # 删完模板行后低于这个体量就整篇丢弃（只按行数会误伤单段短文）
        "min_lines": 1,
        "min_chars_left": 200,
        "min_line_chars": 20,
    },
    # ---------------- 3. 启发式过滤 ----------------
    "heuristics": {
        "gopher": True,
        "c4": True,
        "llama3": True,
        "thresholds": {},
        # 消融：对每条规则做 leave-one-out，报告"去掉它之后放进来多少" 
        "ablate": False,
    },
    # ---------------- 4. 基准去污染 ----------------
    "decontamination": {
        "enabled": True,
        "ngram": 13,
        "use_lcs": True,
        "lcs_min_tokens": 13,
        "lcs_coverage": 0.60,
    },
    # ---------------- 5. 模型过滤 ----------------
    "model_filters": {
        "langid": {"enabled": True, "keep": ["en"], "min_confidence": 0.5},
        "quality": {
            "enabled": True,
            # composite = 用启发式特征合成"教师分"(0-5)，替代昂贵的 70B 标注
            "teacher": "composite",
            "sample_size": 400,
            "threshold": 3.0,
            # >0 时改用分位数截断（保留这个比例），绝对阈值只作为它的结果被记录
            "keep_fraction": 0.0,
            "holdout": 0.25,
        },
    },
    # ---------------- 6. 数据配比 ----------------
    "mix": {
        "enabled": True,
        # 0 表示按比例直接抽样，不放大
        "target_tokens": 0,
        "ratios": {"web": 0.50, "math": 0.25, "code": 0.17, "multi": 0.08},
        # 欠采样领域是否上采样 (DeepSeek 做法)
        "upsample": True,
        # 上采样倍数上限：语料就那么多，硬凑只会把同一篇复制几十遍
        "max_repeat": 2.0,
    },
    # ---------------- 7. 分词器 ----------------
    "tokenizer": {
        "vocab_size": 4096,
        "space_mark": "\u2581",  # ▁
        "train_docs": 4000,
        "min_frequency": 2,
    },
    # ---------------- 8. 打包 ----------------
    "pack": {
        "seq_len": 1024,
        # 单条样本超过 seq_len 时的处理：drop | truncate | split
        "overlong": "split",
        "fim_rate": 0.10,
        "reset_attention": True,
    },
    # ---------------- 9. 分阶段训练 ----------------
    "schedule": {
        "enabled": True,
        "stages": [
            {"name": "short_ctx", "tokens": 0.85, "seq_len": 4096,
             "ratios": {"web": 0.55, "math": 0.20, "code": 0.17, "multi": 0.08}},
            {"name": "long_ctx", "tokens": 0.10, "seq_len": 32768,
             "ratios": {"web": 0.60, "math": 0.15, "code": 0.18, "multi": 0.07}},
            {"name": "anneal", "tokens": 0.05, "seq_len": 8192,
             "ratios": {"web": 0.30, "math": 0.35, "code": 0.30, "multi": 0.05},
             "lr_decay_to_zero": True, "curated_only": True},
        ],
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """递归合并：override 覆盖 base，但 dict 是逐 key 合并而不是整体替换。"""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class DotDict(dict):
    """支持 ``d.extract.backend`` 与 ``d["extract"]["backend"]`` 两种写法。

    配置文件写起来越像伪代码越好，所以嵌套字典也允许点号访问。
    """

    def __getattr__(self, item: str):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value) -> None:
        self[key] = _wrap(value)


def _wrap(obj):
    if isinstance(obj, dict):
        return DotDict({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


class Config:
    """轻量配置对象，支持 ``cfg.extract.backend`` 与 ``cfg["extract"]["backend"]``。"""

    def __init__(self, data: dict[str, Any], path: str | Path | None = None):
        self._data = _wrap(data)
        self.path = Path(path) if path else None

    def __getattr__(self, item: str) -> Any:
        try:
            return self._data[item]
        except KeyError as exc:  # pragma: no cover - 拼错 key 时才触发
            raise AttributeError(f"配置里没有 '{item}'") from exc

    def __getitem__(self, item: str) -> Any:
        return self._data[item]

    def get(self, item: str, default: Any = None) -> Any:
        return self._data.get(item, default)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def path_for(self, key: str) -> Path:
        """取 ``paths.<key>`` 并解析成绝对路径（相对仓库根目录）。"""
        raw = self._data["paths"][key]
        p = Path(raw)
        if p.is_absolute():
            return p
        root = Path(self._data.get("_root", "."))
        return (root / p).resolve()

    def with_overrides(self, overrides: list[str]) -> "Config":
        """应用 ``a.b=1`` 形式的命令行覆盖。"""
        data = copy.deepcopy(self._data)
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"覆盖项需要 key=value 形式: {item!r}")
            key, raw = item.split("=", 1)
            node = data
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = _coerce(raw)
        return Config(data, self.path)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config(project={self._data.get('project')!r}, path={self.path})"


def _coerce(raw: str) -> Any:
    """把命令行字符串转成合适的 Python 类型。"""
    low = raw.strip().lower()
    if low in {"true", "yes"}:
        return True
    if low in {"false", "no"}:
        return False
    if low in {"null", "none"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw.startswith("[") or raw.startswith("{"):
        return yaml.safe_load(raw)
    return raw


def load_config(path: str | Path | None = None) -> Config:
    """加载 YAML 配置并叠在默认值上。"""
    data = copy.deepcopy(DEFAULTS)
    resolved = None
    if path:
        resolved = Path(path).resolve()
        with open(resolved, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        data = _deep_merge(data, user)
    # 仓库根 = 配置文件所在目录的上一级（configs/demo.yaml -> repo/）
    root = resolved.parent.parent if resolved else Path(".").resolve()
    data["_root"] = str(root)
    return Config(data, resolved)
