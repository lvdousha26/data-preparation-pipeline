"""Stage 7 · BPE 分词器 —— 从零实现

PPT 第 22–27 页。为什么需要它：网络吃向量，文本是字节，token 是两者之间的
映射表。字节级 one-hot 的问题是序列太长（4K 词的文档 = 20K 字节，注意力 O(n²)）
且信息密度低。

BPE 训练（第 25 页）：
    1. 预分词（正则切块，merge 不跨块）
    2. 初始化词表 = 所有出现的字节/字符
    3. 统计：跨语料找最高频的相邻对
    4. 合并：把所有出现替换成新 token，词表 +1
    5. 重复 3–4 直到目标词表大小

第 26 页那张完整的 merge 表（8 次合并、每一步的计数与剩余 pretoken）
在 ``tests/test_tokenizer.py`` 里被逐行复现 —— 这是本仓库对 PPT 最严格的一处对齐。

实现上的两个选择：

* **基础符号用 unicode 字符而不是 256 个字节**。GPT/Llama 是 byte-level BPE，
  好处是任何文本都能编码（不会 UNK）。这里为了中文和那段 `_ l o w` 例子
  干净可读，用字符级基础表，等价于 SentencePiece 的 char 起点。
  想切 byte-level 只需改 ``_base_symbols``。
* **增量统计**。朴素实现每次合并都全量重数一遍所有 pair；语料一大就废。
  这里维护 ``pair_counts`` 与 ``pair -> words`` 倒排，只重算受影响的词。
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch

# GPT-2 预分词正则的简化版：字母串 / 数字 / 符号串 / 空白，加上英文缩写
_PRETOKEN = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)"
    r"| ?[A-Za-z]+"
    r"| ?[0-9]+"
    r"| ?[^\sA-Za-z0-9]+"
    r"|\s+"
)

SPECIAL_TOKENS = ["<|pad|>", "<|endoftext|>", "<|fim_begin|>", "<|fim_hole|>",
                  "<|fim_end|>"]


class BPETokenizer:
    """一个最小但完整的 BPE：train / encode / decode / save / load。"""

    def __init__(self, space_mark: str = "\u2581"):
        self.space_mark = space_mark
        self.merges: list[tuple[str, str]] = []
        self.ranks: dict[tuple[str, str], int] = {}
        self.vocab: list[str] = []
        self.token_to_id: dict[str, int] = {}
        self.special_tokens: dict[str, int] = {}
        self._cache: dict[str, list[str]] = {}

    # ---------------------------------------------------------------- #
    # 预分词
    # ---------------------------------------------------------------- #
    def pretokenize(self, text: str) -> list[str]:
        """切成不跨块的单元，并把词首空格换成 space_mark（PPT 里写作 `_`）。"""
        out: list[str] = []
        for m in _PRETOKEN.finditer(text):
            chunk = m.group(0)
            if not chunk:
                continue
            if chunk.startswith(" "):
                chunk = self.space_mark + chunk[1:]
            elif chunk[0].isspace():
                # 换行/多空格统一折成一个空格标记，避免把 \n 当成不同 token
                chunk = self.space_mark
            out.append(chunk)
        return out

    # ---------------------------------------------------------------- #
    # 训练
    # ---------------------------------------------------------------- #
    def train(self, texts, vocab_size: int = 4096, min_frequency: int = 2,
              verbose: bool = False) -> "BPETokenizer":
        word_freq: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for chunk in self.pretokenize(text):
                word_freq[tuple(chunk)] += 1
        if not word_freq:
            raise RuntimeError("训练语料为空")

        base = sorted({ch for w in word_freq for ch in w})
        self.vocab = list(base)
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.merges = []
        self.ranks = {}
        self._cache.clear()

        # 增量统计结构
        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_words: dict[tuple[str, str], set[tuple[str, ...]]] = defaultdict(set)
        for w, f in word_freq.items():
            for p in _pairs(w):
                pair_counts[p] += f
                pair_words[p].add(w)

        target_merges = max(0, vocab_size - len(self.vocab))
        for step in range(target_merges):
            if not pair_counts:
                break
            # 计数优先；同分时取字典序最小的一对 —— 与 PPT 第 26 页的示例一致
            # （(_,l) 和 (o,w) 都是 7 次，示例选了更靠左的 (_,l)）
            pair, count = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if count < min_frequency:
                break
            a, b = pair
            new_sym = a + b
            self.merges.append((a, b))
            self.ranks[(a, b)] = len(self.merges) - 1
            self.vocab.append(new_sym)
            self.token_to_id[new_sym] = len(self.vocab) - 1

            affected = list(pair_words[pair])
            for w in affected:
                f = word_freq.pop(w, 0)
                if not f:
                    continue
                # 撤掉旧贡献
                for p in _pairs(w):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    s = pair_words.get(p)
                    if s:
                        s.discard(w)
                        if not s:
                            pair_words.pop(p, None)
                # 合并并加回新贡献
                nw = _merge_pair(w, a, b)
                word_freq[nw] += f
                for p in _pairs(nw):
                    pair_counts[p] += f
                    pair_words[p].add(nw)
            if verbose and (step + 1) % 256 == 0:
                print(f"  merge {step + 1}/{target_merges}: {a!r}+{b!r} "
                      f"(count={count})")

        # 特殊 token 追加在普通词表之后
        self.special_tokens = {}
        for name in SPECIAL_TOKENS:
            self.special_tokens[name] = len(self.vocab)
            self.vocab.append(name)
        return self

    # ---------------------------------------------------------------- #
    # 编码 / 解码
    # ---------------------------------------------------------------- #
    def _encode_chunk(self, chunk: str) -> list[str]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        symbols = list(chunk)
        while len(symbols) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(symbols) - 1):
                r = self.ranks.get((symbols[i], symbols[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:
                break
            symbols[best_i:best_i + 2] = [symbols[best_i] + symbols[best_i + 1]]
        self._cache[chunk] = symbols
        return symbols

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        ids: list[int] = []
        base = len(self.vocab)
        for chunk in self.pretokenize(text):
            for tok in self._encode_chunk(chunk):
                tid = self.token_to_id.get(tok)
                if tid is None:
                    # 没见过的字符：退化成 UTF-8 字节（GPT-2 byte-level 的思路），
                    # 保证 encode/decode 无损 —— 任何文本都能编码，不会 UNK
                    ids.extend(base + b for b in tok.encode("utf-8"))
                else:
                    ids.append(tid)
        if add_eot:
            ids.append(self.special_tokens["<|endoftext|>"])
        return ids

    def decode(self, ids: list[int]) -> str:
        inv = {v: k for k, v in self.special_tokens.items()}
        out: list[str] = []
        pending: list[int] = []
        for i in ids:
            if i in inv:
                if pending:
                    out.append(bytes(pending).decode("utf-8", errors="replace"))
                    pending = []
                if inv[i] == "<|endoftext|>":
                    out.append("\n")
                continue
            if i >= len(self.vocab):        # byte fallback 区间
                pending.append(i - len(self.vocab))
                continue
            if pending:
                out.append(bytes(pending).decode("utf-8", errors="replace"))
                pending = []
            out.append(self.vocab[i])
        if pending:
            out.append(bytes(pending).decode("utf-8", errors="replace"))
        return "".join(out).replace(self.space_mark, " ").lstrip()

    # ---------------------------------------------------------------- #
    # 持久化
    # ---------------------------------------------------------------- #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "space_mark": self.space_mark,
            "merges": [list(m) for m in self.merges],
            "vocab": self.vocab,
            "special_tokens": self.special_tokens,
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(space_mark=data.get("space_mark", "\u2581"))
        tok.vocab = data["vocab"]
        tok.token_to_id = {t: i for i, t in enumerate(tok.vocab)}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.ranks = {m: i for i, m in enumerate(tok.merges)}
        tok.special_tokens = data.get("special_tokens", {})
        return tok

    # ---------------------------------------------------------------- #
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def __repr__(self) -> str:  # pragma: no cover
        return f"BPETokenizer(vocab={self.vocab_size}, merges={len(self.merges)})"


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _pairs(word: tuple[str, ...]):
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


def _merge_pair(word: tuple[str, ...], a: str, b: str) -> tuple[str, ...]:
    out: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def train_worked_example(space_mark: str = "_", merges: int = 8) -> BPETokenizer:
    """复现 PPT 第 25–26 页的 8 步合并序列。

    语料（括号内为出现次数）：
        5× " low"  2× " lowest"  6× " newer"  3× " wider"
    期望：
        1 (e,r)->er 9   2 (_,l)->_l 7   3 (_l,o)->_lo 7   4 (_lo,w)->_low 7
        5 (_,n)->_n 6   6 (_n,e)->_ne 6 7 (_ne,w)->_new 6 8 (_new,er)->_newer 6

    基础字符表是 {_, d, e, i, l, n, o, r, s, t, w} 共 11 个，所以
    vocab_size = 11 + 8 正好产出 8 次合并。
    """
    corpus = [" low"] * 5 + [" lowest"] * 2 + [" newer"] * 6 + [" wider"] * 3
    tok = BPETokenizer(space_mark=space_mark)
    return tok.train(corpus, vocab_size=len(_base_chars(corpus)) + merges,
                     min_frequency=1)


def _base_chars(corpus: list[str]) -> set[str]:
    tok = BPETokenizer(space_mark="_")
    return {ch for text in corpus for pre in tok.pretokenize(text) for ch in pre}


# --------------------------------------------------------------------------- #
# Stage 入口
# --------------------------------------------------------------------------- #
def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    conf = cfg.tokenizer
    stats = StageStats(stage="tokenizer")
    docs = list(ds_in.iter_docs())
    stats.docs_in = len(docs)

    if not docs:
        ds_out.write_docs([])
        stats.details = {"skipped": "上游没有剩下任何文档"}
        ds_out.write_stats(stats)
        return stats

    with Stopwatch() as sw_train:
        limit = int(conf.get("train_docs", 4000))
        texts = [d["text"] for d in docs[:limit]]
        tok = BPETokenizer(space_mark=conf.get("space_mark", "\u2581"))
        tok.train(texts, vocab_size=int(conf.vocab_size),
                  min_frequency=int(conf.get("min_frequency", 2)))

    out_path = ds_out.ensure().root / "bpe.json"
    tok.save(out_path)

    # 压缩率：字符数 / token 数；顺便算全量 token 数（下一级打包要用）
    with Stopwatch() as sw_eval:
        n_tokens_total = 0
        chars_total = 0
        for d in docs:
            ids = tok.encode(d["text"])
            n_tokens_total += len(ids)
            chars_total += len(d["text"])
        sample = docs[: min(200, len(docs))]
        total_chars = sum(len(d["text"]) for d in sample)
        total_tokens = sum(len(tok.encode(d["text"])) for d in sample) or 1
        roundtrip = 0
        for d in sample[:20]:
            restored = "".join(tok.decode(tok.encode(d["text"])).split())
            original = "".join(d["text"].split())
            if restored == original:
                roundtrip += 1

    ds_out.write_docs(docs)
    stats.docs_out = len(docs)
    stats.tokens_out = n_tokens_total

    stats.elapsed_s = round(sw_train.elapsed + sw_eval.elapsed, 3)
    stats.details = {
        "vocab_size": tok.vocab_size,
        "merges": len(tok.merges),
        "train_docs": len(texts),
        "chars_per_token": round(chars_total / n_tokens_total, 3) if n_tokens_total else 0.0,
        "bytes_per_token_utf8": round(
            sum(len(d["text"].encode("utf-8")) for d in sample) / total_tokens, 3
        ) if total_tokens else 0.0,
        "roundtrip_ok": f"{roundtrip}/{min(20, len(sample))}",
        "first_merges": [f"{a}+{b}" for a, b in tok.merges[:12]],
        "tokenizer_path": str(out_path),
        "train_s": round(sw_train.elapsed, 3),
    }
    ds_out.write_stats(stats)
    return stats
