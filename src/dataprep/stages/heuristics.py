"""Stage 3 · 启发式过滤 —— Gopher 表 + C4 规则 + Llama 3 增补

这一级是"廉价而有效"的主力：全部是文档内部的统计量，纯 CPU，单篇微秒级。
PPT 第 13 页那张 Gopher 表后来成了行业基线，FineWeb 直接拿它当默认配置；
第 14 页的 C4 消融说明**不是每条规则都有用** —— 所以要能逐条开关做消融，
这也是本模块把规则做成声明式的原因。

三层规则：
``gopher``
    重复行/重复段落占比、top-n-gram 占比、重复 n-gram 覆盖率（n=2..10）、
    词数区间、平均词长、非字母词占比、省略号结尾行占比、停用词检查
``c4``
    行尾标点、bad words、lorem ipsum、javascript、花括号、policy 页
``llama3``
    文档内重复 n-gram 覆盖（自动生成/模板内容）、dirty word 计数、
    token 分布 KL（抓 base64 / 日志 / hex dump 这类"非语言"文本）

⚠️ 注意 ``c4.curly_brace``：C4 用它过滤网页，但对代码语料是灾难。
默认仅在 category=web 时启用，代码域关闭。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens

# --------------------------------------------------------------------------- #
# 规则表
# --------------------------------------------------------------------------- #
# PPT 第 13 页，原样录入。数值随 n 增大而收紧。
GOPHER_DEFAULTS: dict[str, float] = {
    "max_duplicate_line_fraction": 0.30,
    "max_duplicate_paragraph_fraction": 0.30,
    "max_top_2gram_fraction": 0.20,
    "max_top_3gram_fraction": 0.18,
    "max_top_4gram_fraction": 0.16,
    "max_dup_5gram_fraction": 0.15,
    "max_dup_6gram_fraction": 0.14,
    "max_dup_7gram_fraction": 0.13,
    "max_dup_8gram_fraction": 0.12,
    "max_dup_9gram_fraction": 0.11,
    "max_dup_10gram_fraction": 0.10,
    "min_words": 50,
    "max_words": 100_000,
    "min_mean_word_length": 3.0,
    "max_mean_word_length": 10.0,
    "max_non_alpha_word_fraction": 0.20,
    "max_ellipsis_line_fraction": 0.30,
    "min_stopword_count": 2,
}

C4_DEFAULTS: dict[str, float] = {
    # C4 要求"所有行都以终止标点结尾"；这里放宽成占比阈值，斜率更平滑
    "min_terminal_punct_fraction": 0.90,
    "max_bad_word_count": 0,
    "allow_curly_brace": 0.0,  # 0 = 出现 { 就丢（仅 web 域）
}

LLAMA3_DEFAULTS: dict[str, float] = {
    "max_dup_ngram_span": 0.20,   # 大段重复 -> 模板/自动生成
    "max_dirty_word_count": 3,
    # 正常英文散文 ~0.75–1.2 nats；日志/hex/base64 会到 2.5 以上
    "max_token_kl": 1.8,
}

# 按领域关掉某些规则。PPT 第 3 页就写了：代码、数学、多语言各有独立的流水线，
# 把网页的启发式规则直接套上去只会误杀 —— 比如 "出现花括号就丢"、"每行都要有句号"。
DOMAIN_SKIP: dict[str, set[str]] = {
    "code": {"c4.curly_brace", "c4.terminal_punct", "llama3.token_kl"},
    "math": {"c4.curly_brace", "c4.terminal_punct", "llama3.token_kl"},
}

# 多语言停用词。Gopher 的这条规则本意是"判断这是不是自然语言"，
# 所以词表要按语种覆盖；只用英文词表会把西语/法语页面全判死，
# 而语言识别本该是后面 model_filter 的活（第 18 页 fastText 那一级）。
STOPWORDS = {
    # en
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "we", "is", "are", "was", "were",
    # es
    "el", "la", "de", "que", "y", "en", "los", "se", "del", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "es", "lo",
    # fr
    "le", "les", "des", "et", "du", "est", "pour", "dans", "qui", "au",
    "pas", "ce", "une", "sur",
    # de
    "der", "die", "und", "den", "von", "zu", "das", "mit", "sich", "auf",
    "für", "ist", "im", "dem", "nicht", "ein", "eine",
    # zh
    "的", "是", "在", "了", "和", "有", "不", "这", "我",
}
_BAD_WORDS = {
    "lorem ipsum", "javascript", "terms of use", "privacy policy",
    "cookie policy", "all rights reserved", "sign up for our newsletter",
}
_DIRTY_WORDS = {
    "porn", "xxx", "casino", "viagra", "cialis", "escort", "sex", "nude",
}
_TERMINAL_PUNCT = re.compile(r"[.!?\"')\];:。！？…]$")
_WORD_RE = re.compile(r"\S+")
_ALPHA_RE = re.compile(r"[A-Za-z\u4e00-\u9fff]")

# "教育价值"信号：解释性连接词、定义句式、数字密度，以及反面的促销词。
# FineWeb-Edu 的 70B 教师本质上就是在学这种"这段文字有没有在解释一件事"。
EXPLAIN_MARKERS = ("because", "therefore", "which is why", "so that", "since ",
                   "note that", "in other words", "as a result", "for example",
                   "this means", "the reason")
DEFINITION_MARKERS = (" is a ", " refers to ", " consists of ", " means that ",
                      " is called ", " is defined as ", " we define ")
PROMO_MARKERS = ("buy now", "free shipping", "discount", "click here", "limited time",
                 "best price", "order today", "subscribe now")


@dataclass
class Rule:
    name: str
    feat: str         # 对应 compute_features() 里的字段名
    key: str          # 对应阈值名（可与 feat 不同，如 n_words 用 min_words/max_words 两个阈值）
    op: str           # "<=" | ">=" | "=="
    family: str
    desc: str

    def violated(self, value: float, threshold: float) -> bool:
        if self.op == "<=":
            return value > threshold
        if self.op == ">=":
            return value < threshold
        return value == threshold


GOPHER_RULES = [
    Rule("gopher.duplicate_line", "duplicate_line_fraction", "max_duplicate_line_fraction",
         "<=", "gopher", "重复行占比"),
    Rule("gopher.duplicate_paragraph", "duplicate_paragraph_fraction",
         "max_duplicate_paragraph_fraction", "<=", "gopher", "重复段落占比"),
    Rule("gopher.top_2gram", "max_top_2gram_fraction", "max_top_2gram_fraction",
         "<=", "gopher", "最高频 2-gram 字符占比"),
    Rule("gopher.top_3gram", "max_top_3gram_fraction", "max_top_3gram_fraction",
         "<=", "gopher", "最高频 3-gram 字符占比"),
    Rule("gopher.top_4gram", "max_top_4gram_fraction", "max_top_4gram_fraction",
         "<=", "gopher", "最高频 4-gram 字符占比"),
    Rule("gopher.dup_5gram", "max_dup_5gram_fraction", "max_dup_5gram_fraction",
         "<=", "gopher", "重复 5-gram 字符占比"),
    Rule("gopher.dup_6gram", "max_dup_6gram_fraction", "max_dup_6gram_fraction",
         "<=", "gopher", "重复 6-gram 字符占比"),
    Rule("gopher.dup_7gram", "max_dup_7gram_fraction", "max_dup_7gram_fraction",
         "<=", "gopher", "重复 7-gram 字符占比"),
    Rule("gopher.dup_8gram", "max_dup_8gram_fraction", "max_dup_8gram_fraction",
         "<=", "gopher", "重复 8-gram 字符占比"),
    Rule("gopher.dup_9gram", "max_dup_9gram_fraction", "max_dup_9gram_fraction",
         "<=", "gopher", "重复 9-gram 字符占比"),
    Rule("gopher.dup_10gram", "max_dup_10gram_fraction", "max_dup_10gram_fraction",
         "<=", "gopher", "重复 10-gram 字符占比"),
    Rule("gopher.min_words", "n_words", "min_words", ">=", "gopher", "词数下限"),
    Rule("gopher.max_words", "n_words", "max_words", "<=", "gopher", "词数上限"),
    Rule("gopher.mean_word_length", "mean_word_length", "min_mean_word_length",
         ">=", "gopher", "平均词长下限"),
    Rule("gopher.max_mean_word_length", "mean_word_length", "max_mean_word_length",
         "<=", "gopher", "平均词长上限"),
    Rule("gopher.non_alpha_words", "non_alpha_word_fraction",
         "max_non_alpha_word_fraction", "<=", "gopher", "非字母词占比"),
    Rule("gopher.ellipsis_lines", "ellipsis_line_fraction",
         "max_ellipsis_line_fraction", "<=", "gopher", "省略号结尾行占比"),
    Rule("gopher.stopwords", "stopword_count", "min_stopword_count",
         ">=", "gopher", "停用词出现次数"),
]

C4_RULES = [
    Rule("c4.terminal_punct", "terminal_punct_fraction", "min_terminal_punct_fraction",
         ">=", "c4", "行尾终止标点占比"),
    Rule("c4.bad_words", "bad_word_count", "max_bad_word_count", "<=", "c4", "样板套话计数"),
    Rule("c4.curly_brace", "has_curly_brace", "allow_curly_brace", "<=", "c4", "出现花括号"),
]

LLAMA3_RULES = [
    Rule("llama3.dup_ngram_span", "max_dup_ngram_span", "max_dup_ngram_span",
         "<=", "llama3", "文档内大段重复 n-gram 覆盖"),
    Rule("llama3.dirty_words", "dirty_word_count", "max_dirty_word_count",
         "<=", "llama3", "dirty word 计数"),
    Rule("llama3.token_kl", "max_token_kl", "max_token_kl", "<=", "llama3",
         "token 分布 KL 散度"),
]


# --------------------------------------------------------------------------- #
# 特征抽取
# --------------------------------------------------------------------------- #
def _ngram_dup_stats(text: str, n: int) -> tuple[float, float]:
    """返回 (最高频 n-gram 的字符占比, 重复 n-gram 的字符覆盖率)。

    注意这里 n-gram 是**词级**的，只有字符数参与归一化 —— 这是 Gopher 的口径
    （"fraction of characters in duplicate n-grams"）。如果误用字符级 n-gram，
    任何正常英文都会因为 "tion " / " of t" 这类高频片段直接爆表。
    """
    words = _WORD_RE.findall(text)
    total_chars = sum(len(w) for w in words)
    if len(words) < n or not total_chars:
        return 0.0, 0.0
    counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    top_chars = max(c * sum(len(x) for x in g) for g, c in counts.items())
    dup_chars = sum(c * sum(len(x) for x in g) for g, c in counts.items() if c >= 2)
    return top_chars / total_chars, min(1.0, dup_chars / total_chars)


def _para_dup_fraction(text: str) -> float:
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if len(p.strip()) >= 20]
    if not paras:
        return 0.0
    c = Counter(paras)
    dup = sum(v for v in c.values() if v >= 2)
    return dup / len(paras)


def _line_dup_fraction(text: str) -> float:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return 0.0
    c = Counter(lines)
    dup = sum(v for v in c.values() if v >= 2)
    return dup / len(lines)


def _max_dup_span(text: str, max_n: int = 12) -> float:
    """文档内最长的大段重复：用 12-gram 覆盖率近似。

    自动生成的模板文本（"Q: ... A: ... Q: ..."）会在这个指标上爆表，
    而在正常散文里几乎为 0。
    """
    _, cov = _ngram_dup_stats(text, max_n)
    return cov


def compute_features(text: str) -> dict[str, float]:
    words = _WORD_RE.findall(text)
    n_words = len(words)
    chars = len(text)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    n_lines = len(lines)

    mean_word_len = (sum(len(w) for w in words) / n_words) if n_words else 0.0
    non_alpha = sum(1 for w in words if not _ALPHA_RE.search(w)) / n_words if n_words else 1.0
    ellipsis = sum(1 for ln in lines if ln.rstrip().endswith("...")) / n_lines if n_lines else 0.0
    stopword_count = sum(1 for w in words if w.lower().strip(".,;:!?\"'()") in STOPWORDS)
    # 行尾标点只在"句子级"的行上算：标题、导航、"Home | About" 这类短行
    # 本来就不该以句号结尾，算进去会把所有正常网页都判死。
    sent_lines = [ln for ln in lines if len(ln.split()) >= 8]
    target_lines = sent_lines or lines
    terminal = (sum(1 for ln in target_lines if _TERMINAL_PUNCT.search(ln))
                / len(target_lines)) if target_lines else 1.0

    low = text.lower()
    bad = sum(1 for p in _BAD_WORDS if p in low)
    dirty = sum(low.count(w) for w in _DIRTY_WORDS)

    per100 = 100.0 / max(1, n_words)
    explain = sum(low.count(m) for m in EXPLAIN_MARKERS) * per100
    define = sum(low.count(m) for m in DEFINITION_MARKERS) * per100
    promo = sum(low.count(m) for m in PROMO_MARKERS) * per100
    digits = sum(ch.isdigit() for ch in text) / max(1, chars) * 100

    f: dict[str, float] = {
        "n_words": float(n_words),
        "n_chars": float(chars),
        "n_lines": float(n_lines),
        "mean_word_length": mean_word_len,
        "non_alpha_word_fraction": non_alpha,
        "ellipsis_line_fraction": ellipsis,
        "stopword_count": float(stopword_count),
        "duplicate_line_fraction": _line_dup_fraction(text),
        "duplicate_paragraph_fraction": _para_dup_fraction(text),
        "terminal_punct_fraction": terminal,
        "bad_word_count": float(bad),
        "has_curly_brace": float(1 if "{" in text or "}" in text else 0),
        "max_dup_ngram_span": _max_dup_span(text),
        "dirty_word_count": float(dirty),
        "explain_rate": explain,
        "definition_rate": define,
        "promo_rate": promo,
        "digit_rate": digits,
    }

    # n=2..10：2/3/4 只看 top-1 占比，5..10 看重复覆盖率
    for n in range(2, 11):
        top, dup = _ngram_dup_stats(text, n)
        if n <= 4:
            f[f"max_top_{n}gram_fraction"] = top
        if n >= 5:
            f[f"max_dup_{n}gram_fraction"] = dup
    return f


# --------------------------------------------------------------------------- #
# KL 散度：相对于语料整体分布
# --------------------------------------------------------------------------- #
def _char_trigram_dist(text: str, k: int = 3) -> Counter:
    if len(text) < k:
        return Counter()
    return Counter(text[i:i + k] for i in range(len(text) - k + 1))


def build_reference_distribution(texts, k: int = 3, max_chars: int = 3_000_000) -> Counter:
    ref: Counter = Counter()
    used = 0
    for t in texts:
        if used > max_chars:
            break
        ref.update(_char_trigram_dist(t, k))
        used += len(t)
    return ref


def kl_divergence(doc_dist: Counter, ref: Counter, eps: float = 1e-6) -> float:
    """KL(P_doc || P_ref)，nats。

    高频但语料里罕见的三字符组合 —— base64、hex dump、日志、随机 ID ——
    会把 KL 推高。正常英文散文的 KL 通常在 1~3 nats。
    """
    total_doc = sum(doc_dist.values())
    total_ref = sum(ref.values())
    if not total_doc or not total_ref:
        return 0.0
    kl = 0.0
    for gram, c in doc_dist.items():
        p = c / total_doc
        q = ref.get(gram, 0.0) / total_ref
        kl += p * math.log(p / (q + eps))
    return max(0.0, kl)


# --------------------------------------------------------------------------- #
# Stage 入口
# --------------------------------------------------------------------------- #
def make_thresholds(cfg: Config) -> dict[str, float]:
    th: dict[str, float] = {}
    if cfg.heuristics.get("gopher", True):
        th.update(GOPHER_DEFAULTS)
    if cfg.heuristics.get("c4", True):
        th.update(C4_DEFAULTS)
    if cfg.heuristics.get("llama3", True):
        th.update(LLAMA3_DEFAULTS)
    th.update(cfg.heuristics.get("thresholds") or {})
    return th


def active_rules(cfg: Config) -> list[Rule]:
    rules: list[Rule] = []
    if cfg.heuristics.get("gopher", True):
        rules += GOPHER_RULES
    if cfg.heuristics.get("c4", True):
        rules += C4_RULES
    if cfg.heuristics.get("llama3", True):
        rules += LLAMA3_RULES
    return rules


def evaluate(features: dict[str, float], thresholds: dict[str, float],
             rules: list[Rule]) -> list[str]:
    """返回命中的违规规则名列表（空列表 = 通过）。"""
    hits: list[str] = []
    for r in rules:
        if r.key not in thresholds or r.feat not in features:
            continue
        if r.violated(features[r.feat], thresholds[r.key]):
            hits.append(r.name)
    return hits


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    stats = StageStats(stage="heuristics_filter")
    docs = list(ds_in.iter_docs())
    stats.docs_in = len(docs)
    stats.tokens_in = sum(estimate_tokens(d.get("text", "")) for d in docs)

    rules = active_rules(cfg)
    thresholds = make_thresholds(cfg)
    if not rules:
        ds_out.write_docs(docs)
        stats.docs_out = len(docs)
        stats.tokens_out = stats.tokens_in
        stats.details = {"skipped": True}
        ds_out.write_stats(stats)
        return stats

    with Stopwatch() as sw:
        # 需要 KL 参考分布时先扫一遍（真实规模下用前一版语料的统计量）
        need_kl = any(r.name == "llama3.token_kl" for r in rules)
        ref: Counter | None = None
        if need_kl:
            ref = build_reference_distribution(d["text"] for d in docs)

        kept: list[dict] = []
        reason_counter: Counter[str] = Counter()
        family_counter: Counter[str] = Counter()
        metric_samples: dict[str, list[float]] = {}
        kl_skipped = 0

        for d in docs:
            text = d["text"]
            feats = compute_features(text)
            if ref is not None:
                # 短文档的字符分布估计方差太大，KL 会被"文本短"这件事本身带偏，
                # 所以低于 120 词就不做判断（生产环境按长度分桶校准阈值）。
                if feats["n_words"] >= 120:
                    feats["max_token_kl"] = kl_divergence(_char_trigram_dist(text), ref)
                else:
                    feats["max_token_kl"] = 0.0
                    kl_skipped += 1
            hits = evaluate(feats, thresholds, rules)
            # 领域相关的规则豁免：代码/数学走自己的流水线，网页规则不适用
            skip = DOMAIN_SKIP.get((d.get("meta") or {}).get("category") or "", set())
            if skip:
                hits = [h for h in hits if h not in skip]
            for h in hits:
                reason_counter[h] += 1
                family_counter[h.split(".")[0]] += 1
            # 只在通过/未通过的边界上采样极少量的指标用于报告
            for k in ("n_words", "terminal_punct_fraction", "max_dup_ngram_span"):
                metric_samples.setdefault(k, []).append(feats.get(k, 0.0))
            if hits:
                stats.drop("heuristic:" + hits[0])
                continue
            nd = dict(d)
            meta = dict(nd.get("meta") or {})
            meta["n_words"] = int(feats["n_words"])
            meta["heuristic_score"] = round(
                _quality_proxy(feats, thresholds), 4
            )
            nd["meta"] = meta
            kept.append(nd)

    ds_out.write_docs(kept)
    stats.docs_out = len(kept)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in kept)
    # dropped 里已经按规则拆开记了，这里补一个汇总键方便漏斗展示
    stats.dropped["heuristic_any"] = len(docs) - len(kept)
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "rules_active": len(rules),
        "rules_by_family": dict(Counter(r.family for r in rules)),
        "violations_by_rule": dict(reason_counter.most_common()),
        "violations_by_family": dict(family_counter),
        "kl_skipped_short_docs": kl_skipped,
        "thresholds": thresholds,
        "metric_means": {
            k: round(sum(v) / len(v), 4) for k, v in metric_samples.items() if v
        },
    }
    ds_out.write_stats(stats)
    return stats


def _quality_proxy(feats: dict[str, float], thresholds: dict[str, float],
                   category: str | None = None) -> float:
    """0-5 的廉价质量分，供后面 model_filter 的"教师"复用。

    真实流水线这里是 70B 模型打的分；demo 里没法跑 70B，
    就用一组归一化后的启发式指标做线性组合 —— 关键是**这条蒸馏链路**
    （贵模型标小样本 → 便宜模型学 → 全量推断）和 PPT 第 19 页一致。

    ``category`` 决定"什么算好文本"：代码不该因为不以句号结尾、少了
    "the/of/and" 而被扣分。Llama 3 的做法就是 web / code / math 各训一个
    质量分类器（第 18 页），这里用同一套特征但分域加权。

    两个分项：
    * **clean**（0-1）：重复、模板、乱码的惩罚
    * **edu**（0-1）：解释性连接词 / 定义句式 / 数字密度，减去促销词
    最终 0-5 分 = 5 × (0.55·clean + 0.45·edu)。分开记的好处是，报告里能看出
    "这条文档是被判成垃圾，还是被判成没营养" —— 这是两种完全不同的丢弃。
    """
    clean = 1.0
    clean -= min(0.6, 0.6 * feats.get("duplicate_line_fraction", 0) / 0.30)
    clean -= min(0.4, 0.4 * feats.get("max_dup_ngram_span", 0) / 0.20)
    if category not in {"code", "math"}:
        clean -= min(0.4, max(0.0, (0.90 - feats.get("terminal_punct_fraction", 1.0)) / 0.5) * 0.4)
        clean -= min(0.2, feats.get("non_alpha_word_fraction", 0) / 0.2 * 0.2)
    clean = max(0.0, clean)

    explain = min(1.0, feats.get("explain_rate", 0.0) / 2.0)
    define = min(1.0, feats.get("definition_rate", 0.0) / 1.0)
    digits = min(1.0, feats.get("digit_rate", 0.0) / 2.0)
    promo = min(1.0, feats.get("promo_rate", 0.0) / 1.0)
    edu = max(0.0, 0.5 * explain + 0.3 * define + 0.2 * digits) * (1.0 - 0.7 * promo)

    return max(0.0, min(5.0, 5.0 * (0.55 * clean + 0.45 * edu)))
