"""Stage 5 · 模型过滤 —— 便宜的模型打头阵，贵的模型只用来标注

PPT 第 18–20 页的两级漏斗：

1. **fastText**（~1M 参数，纯 CPU）跑全量：语言识别 + 主题分类，先把非英文剔掉
2. **DistilRoBERTa**（82M）只跑英文子集：质量分类器

以及第 19 页 FineWeb-Edu 的蒸馏配方：

    采样 460K 文档 → 昂贵 LLM 打 0–5 分（教师）
                   → 训练便宜的学生模型
                   → 全量推断，score ≥ 3 留下 1.3T token

这里把教师换成 ``heuristics._quality_proxy``（0–5 的启发式合成分）——
demo 跑不了 70B，但**蒸馏链路本身**（贵标注小样本 → 便宜模型 → 全量推断）
和论文完全一致，换成真 LLM 只需改一个函数。

学生模型：PPT 上是 "embedding(768d) → Linear Reg"。这里用 hashing trick
把词 unigram/bigram 映射到 2^17 维稀疏向量，再接线性回归 —— 同样是
"定长向量 + 线性头"，但零依赖、可在 CPU 上训完 10 万篇。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens
from .heuristics import _quality_proxy, compute_features, make_thresholds
from .mix import categorize

# --------------------------------------------------------------------------- #
# 语言识别
# --------------------------------------------------------------------------- #
_SCRIPTS = {
    "zh": re.compile(r"[\u4e00-\u9fff]"),
    "ja": re.compile(r"[\u3040-\u30ff]"),
    "ko": re.compile(r"[\uac00-\ud7af]"),
    "ru": re.compile(r"[\u0400-\u04ff]"),
    "ar": re.compile(r"[\u0600-\u06ff]"),
}

# 拉丁字母语言的字符 trigram 种子（几段代表性文本）。
# 真实系统这里是 fastText 在 Wikipedia 上训的 n-gram 分类器；
# 这里保留同样的"字符 n-gram 多项式朴素贝叶斯"结构，只是语料极小。
_LATIN_SEEDS: dict[str, str] = {
    "en": (
        "the quick brown fox jumps over the lazy dog. this is a sample of english "
        "text written to distinguish languages. the model learns from data and the "
        "results show that there is a relationship between the size of the training "
        "corpus and the quality of the output."
    ),
    "es": (
        "el rápido zorro marrón salta sobre el perro perezoso. este es un ejemplo de "
        "texto en español escrito para distinguir idiomas. el modelo aprende de los "
        "datos y los resultados muestran que existe una relación entre el tamaño del "
        "corpus y la calidad de la salida."
    ),
    "fr": (
        "le renard brun rapide saute par dessus le chien paresseux. ceci est un "
        "exemple de texte en français écrit pour distinguer les langues. le modèle "
        "apprend à partir des données et les résultats montrent qu'il existe une "
        "relation entre la taille du corpus et la qualité."
    ),
    "de": (
        "der schnelle braune fuchs springt über den faulen hund. dies ist ein "
        "beispiel für deutschen text, der geschrieben wurde, um sprachen zu "
        "unterscheiden. das modell lernt aus daten und die ergebnisse zeigen, dass "
        "es einen zusammenhang zwischen der größe des korpus und der qualität gibt."
    ),
}


def _trigrams(text: str) -> Counter:
    low = text.lower()
    if len(low) < 3:
        return Counter()
    return Counter(low[i:i + 3] for i in range(len(low) - 2))


class LangID:
    """脚本检测 + 拉丁语言字符 trigram 朴素贝叶斯。"""

    def __init__(self):
        self.profiles: dict[str, Counter] = {}
        self.totals: dict[str, int] = {}
        for lang, seed in _LATIN_SEEDS.items():
            c = _trigrams(seed * 3)
            self.profiles[lang] = c
            self.totals[lang] = sum(c.values())
        self.vocab = set().union(*[set(c) for c in self.profiles.values()])

    def predict(self, text: str) -> tuple[str, float]:
        counts = Counter()
        for lang, rx in _SCRIPTS.items():
            n = len(rx.findall(text))
            if n:
                counts[lang] = n
        if counts:
            lang, n = counts.most_common(1)[0]
            return lang, min(1.0, n / max(1, len(text)) * 3)

        tri = _trigrams(text)
        if not tri:
            return "unknown", 0.0
        logp: dict[str, float] = {}
        V = len(self.vocab) + 1
        for lang, prof in self.profiles.items():
            tot = self.totals[lang]
            lp = 0.0
            for g, c in tri.items():
                p = (prof.get(g, 0) + 1) / (tot + V)
                lp += c * math.log(p)
            logp[lang] = lp / sum(tri.values())
        best = max(logp, key=lambda k: logp[k])
        # 温度缩放：logp 是"每 trigram 的平均对数似然"，同类语言之间差异很小
        # （~0.01 nats），直接 softmax 会退化成均匀分布。乘一个温度把差异拉开，
        # 才有可用的置信度。真实系统里 fastText 输出的就是这个已校准的概率。
        temp = 60.0
        m = logp[best] * temp
        denom = sum(math.exp(v * temp - m) for v in logp.values())
        return best, min(1.0, 1.0 / denom)

    def predict_batch(self, texts) -> list[tuple[str, float]]:
        return [self.predict(t) for t in texts]


# --------------------------------------------------------------------------- #
# 学生模型：hashing trick + 线性回归
# --------------------------------------------------------------------------- #
_WORD_RE = re.compile(r"[a-z0-9']+")
_SIG = 1 << 17  # 131072 维


def _hash_feature(s: str) -> int:
    h = 2166136261
    for ch in s:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h & (_SIG - 1)


def featurize(text: str, max_tokens: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """词 unigram + bigram + 几个稠密统计量 -> L2 归一化的稀疏向量。"""
    words = _WORD_RE.findall(text.lower())[:max_tokens]
    idx: list[int] = []
    val: list[float] = []

    # unigram
    for w in words:
        idx.append(_hash_feature("u:" + w))
        val.append(1.0)
    # bigram
    for a, b in zip(words, words[1:]):
        idx.append(_hash_feature(f"b:{a}_{b}"))
        val.append(0.6)

    i = np.asarray(idx, dtype=np.int64)
    v = np.asarray(val, dtype=np.float32)
    if len(i) == 0:
        return i, v
    # 同一 bucket 的特征叠加
    v = np.bincount(i, weights=v, minlength=_SIG).astype(np.float32)
    nz = np.flatnonzero(v)
    vn = v[nz]
    norm = float(np.linalg.norm(vn))
    if norm > 0:
        vn = vn / norm
    return nz.astype(np.int64), vn


@dataclass
class LinearStudent:
    """线性回归头（SGD 训练）。等价于 PPT 里 "embedding → Linear Reg"。"""

    dim: int = _SIG
    lr: float = 0.05
    epochs: int = 12
    l2: float = 1e-5
    seed: int = 0
    w: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    bias: float = 0.0
    train_loss: list[float] = field(default_factory=list)

    def __post_init__(self):
        if self.w.shape[0] != self.dim:
            self.w = np.zeros(self.dim, dtype=np.float32)

    def fit(self, feats: list[tuple[np.ndarray, np.ndarray]], targets: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n = len(feats)
        order = np.arange(n)
        for ep in range(self.epochs):
            rng.shuffle(order)
            total = 0.0
            for i in order:
                idx, val = feats[i]
                if len(idx) == 0:
                    continue
                pred = float(np.dot(self.w[idx], val)) + self.bias
                err = pred - float(targets[i])
                total += err * err
                g = err * self.lr
                self.w[idx] -= g * val + self.lr * self.l2 * self.w[idx]
                self.bias -= g
            self.train_loss.append(round(total / max(1, n), 6))

    def predict_one(self, feat: tuple[np.ndarray, np.ndarray]) -> float:
        idx, val = feat
        if len(idx) == 0:
            return float(self.bias)
        return float(np.dot(self.w[idx], val)) + self.bias

    def predict(self, feats: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        return np.array([self.predict_one(f) for f in feats], dtype=np.float32)

    def n_params(self) -> int:
        return int(np.count_nonzero(self.w))

    def state_dict(self) -> dict:
        return {"dim": self.dim, "bias": self.bias, "nnz": self.n_params(),
                "train_loss": self.train_loss}


# --------------------------------------------------------------------------- #
# Stage 入口
# --------------------------------------------------------------------------- #
def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.model_filters
    stats = StageStats(stage="model_filter")
    docs = list(ds_in.iter_docs())
    stats.docs_in = len(docs)
    stats.tokens_in = sum(estimate_tokens(d.get("text", "")) for d in docs)

    qual_conf = conf.get("quality") or {}
    details: dict = {}

    with Stopwatch() as sw:
        # 语言识别已经在 langid 阶段做过（它更便宜，要更早跑）
        if qual_conf.get("enabled", True) and docs:
            thresholds = make_thresholds(cfg)
            # 教师标注：在采样集上算 0-5 分（贵，这里用启发式合成代理）
            sample_size = min(int(qual_conf.get("sample_size", 400)), len(docs))
            rng = np.random.default_rng(int(cfg.seed))
            sample_idx = rng.choice(len(docs), size=sample_size, replace=False)

            with Stopwatch() as sw_feat:
                feats_all = [featurize(d["text"]) for d in docs]
            details.setdefault("quality", {})["featurize_s"] = round(sw_feat.elapsed, 3)

            cats = [categorize(d) for d in docs]
            teacher_scores = np.zeros(len(docs), dtype=np.float32)
            for i in sample_idx:
                ft = compute_features(docs[i]["text"])
                teacher_scores[i] = _quality_proxy(ft, thresholds, category=cats[i])

            # 划分 train / holdout
            holdout_frac = float(qual_conf.get("holdout", 0.25))
            perm = rng.permutation(sample_size)
            n_hold = max(1, int(sample_size * holdout_frac))
            hold_idx = sample_idx[perm[:n_hold]]
            train_idx = sample_idx[perm[n_hold:]]

            student = LinearStudent(seed=int(cfg.seed))
            student.fit([feats_all[i] for i in train_idx],
                        teacher_scores[train_idx] / 5.0)

            # 蒸馏质量评估
            pred_hold = student.predict([feats_all[i] for i in hold_idx]) * 5.0
            y = teacher_scores[hold_idx]
            if len(y) > 2:
                corr = float(np.corrcoef(pred_hold, y)[0, 1]) if np.std(pred_hold) > 0 else 0.0
                mae = float(np.mean(np.abs(pred_hold - y)))
                agree = float(np.mean(np.abs(pred_hold - y) <= 0.75))
            else:
                corr = mae = agree = 0.0

            # 全量推断
            scores_all = student.predict(feats_all) * 5.0
            thr = float(qual_conf.get("threshold", 3.0))
            keep_fraction = float(qual_conf.get("keep_fraction", 0.0) or 0.0)
            per_cat_thr: dict[str, float] = {}
            if keep_fraction > 0:
                # 分位数截断：教师分的绝对刻度依赖具体语料，跨语料不可比。
                # FineWeb-Edu 报的是 "score>=3 留下 1.3T/15T"（约 9%），
                # 生产上真正可复现的是"留多少比例"，绝对阈值只是它的结果。
                # 分域取分位：代码/数学的分数本来就和网页不同分布。
                for cat in sorted(set(cats)):
                    idx = np.array([i for i, c in enumerate(cats) if c == cat])
                    per_cat_thr[cat] = float(np.quantile(scores_all[idx],
                                                         1.0 - keep_fraction))
            kept = []
            for d, s, cat in zip(docs, scores_all, cats):
                cutoff = per_cat_thr.get(cat, thr) if per_cat_thr else thr
                if s >= cutoff:
                    d.setdefault("meta", {})
                    d["meta"] = {**d["meta"], "quality_score": round(float(s), 3)}
                    kept.append(d)
                else:
                    stats.drop("quality_below_threshold")

            details["quality"] = {
                "teacher": qual_conf.get("teacher", "composite"),
                "labeled_docs": int(sample_size),
                "train_docs": len(train_idx),
                "holdout_docs": len(hold_idx),
                "teacher_mean": round(float(teacher_scores[sample_idx].mean()), 3),
                "student_params_nonzero": student.n_params(),
                "student_dims": student.dim,
                "spearman_like_corr": round(corr, 4),
                "mae": round(mae, 4),
                "agreement_within_0.75": round(agree, 4),
                "threshold": round(thr, 4),
                "per_category_threshold": {k: round(v, 4) for k, v in per_cat_thr.items()},
                "threshold_mode": ("quantile keep_fraction=" + str(keep_fraction))
                if keep_fraction > 0 else "absolute",
                "kept": len(kept),
                "score_quantiles": {
                    q: round(float(np.quantile(scores_all, q)), 3)
                    for q in (0.1, 0.25, 0.5, 0.75, 0.9)
                },
            }
            docs = kept

    ds_out.write_docs(docs)
    stats.docs_out = len(docs)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in docs)
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = details
    ds_out.write_stats(stats)
    return stats
