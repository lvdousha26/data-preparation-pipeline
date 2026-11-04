"""Stage 1 · 文本抽取 —— WET ✘ / WARC + 正文抽取 ✔

PPT 第 4 页给的对比很直白：

* **WET** 是 Common Crawl 预抽取好的纯文本，导航栏、"We use cookies"、
  "Share on Facebook"、版权行全在里面 —— 直接拿来训，模型会学到大量模板垃圾。
* **WARC** 是原始 HTML，可以自己控制抽取规则。FineWeb 用 trafilatura 从
  WET 换成 WARC 重新抽，模型指标可测量地变好。

这里实现三种 backend：

``wet``
    模拟"直接吃 WET"：只做最小清洗，保留所有 boilerplate（对照组）
``html``
    零依赖的正文抽取器（默认）：去 script/style/nav/footer/aside，
    优先取 ``<article>/<main>``，并按 Llama 3 的做法保留 ``<img alt>``
    —— 数学公式常常只以 alt 文本形式存在，丢掉就再也找不回来
``trafilatura``
    生产级后端，装了就自动用（``pip install trafilatura``）

真实场景下这一级跑在 MapReduce/Spark 上、以十亿网页为单位；这里的接口
保持"一条文档进、一条文档出"的无状态形式，方便直接搬到任何分布式框架。
"""

from __future__ import annotations

import html as html_lib
import re
from html.parser import HTMLParser
from typing import Iterator

from ..config import Config
from ..io import Dataset, Doc, StageStats, Stopwatch, estimate_tokens, text_sha1

# --------------------------------------------------------------------------- #
# 零依赖正文抽取
# --------------------------------------------------------------------------- #
_DROP_TAGS = {
    "script", "style", "noscript", "svg", "iframe", "form", "button", "select",
    "nav", "footer", "header", "aside", "template", "canvas", "object", "embed",
}
_BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
    "section", "article", "blockquote", "pre", "table", "ul", "ol", "dd", "dt",
}
# 正文容器优先级：越高越像正文
_MAIN_TAGS = {"article": 3, "main": 2, "body": 1}
# 常见的正文容器 class/id 关键词（readability 的简化版）
_MAIN_HINT = re.compile(
    r"(article|content|post|story|entry|main|body|markdown|prose)", re.I
)
_JUNK_HINT = re.compile(
    r"(comment|sidebar|footer|header|menu|nav|share|social|related|promo|"
    r"banner|advert|cookie|subscribe|breadcrumb|toolbar|modal|popup)",
    re.I,
)


class _TextExtractor(HTMLParser):
    """把 HTML 变成"一行一段"的纯文本，并记录每段所在的容器权重。"""

    def __init__(self, keep_alt_text: bool = True):
        super().__init__(convert_charrefs=True)
        self.keep_alt_text = keep_alt_text
        self.parts: list[tuple[float, str]] = []  # (权重, 文本行)
        self._skip_depth = 0
        self._context: list[tuple[str, float]] = []  # 标签栈 + 权重
        self._buf: list[str] = []
        self._title: list[str] | None = None
        self._in_title = False
        self._in_pre = False
        self.title = ""

    # -- 内部 ---------------------------------------------------------- #
    def _weight(self) -> float:
        return max((w for _, w in self._context), default=0.5)

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf.clear()
        if text:
            self.parts.append((self._weight(), text))

    # -- HTMLParser 回调 ------------------------------------------------ #
    def handle_starttag(self, tag: str, attrs_list):
        tag = tag.lower()
        attrs = {k.lower(): (v or "") for k, v in attrs_list}
        if tag == "title":
            self._in_title = True
            self._title = []
            return
        if tag == "pre":
            # <pre> 里的换行是语义的一部分（日志、代码），不能压成一行
            self._in_pre = True
        if tag == "img":
            # Llama 3 的做法：保留 alt，公式常藏在这里
            if self.keep_alt_text and not self._skip_depth:
                alt = attrs.get("alt", "").strip()
                if alt:
                    self._buf.append(f" [alt: {alt}] ")
            return
        if tag in _DROP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return

        weight = self._weight()
        if tag in _MAIN_TAGS:
            weight = _MAIN_TAGS[tag]
        else:
            hint = f"{attrs.get('class', '')} {attrs.get('id', '')} {attrs.get('role', '')}"
            if hint.strip() and _MAIN_HINT.search(hint):
                weight = max(weight, 1.5)
            if hint.strip() and _JUNK_HINT.search(hint):
                weight = min(weight, 0.1)
        self._context.append((tag, weight))
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if tag == "pre":
            self._in_pre = False
        if tag == "title":
            self._in_title = False
            self.title = re.sub(r"\s+", " ", "".join(self._title or [])).strip()
            self._title = None
            return
        if tag in _DROP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in _BLOCK_TAGS:
            self._flush()
        # 弹出到最近的同名标签
        for i in range(len(self._context) - 1, -1, -1):
            if self._context[i][0] == tag:
                del self._context[i:]
                break

    def handle_data(self, data: str):
        if self._in_title:
            assert self._title is not None
            self._title.append(data)
            return
        if self._skip_depth:
            return
        if self._in_pre:
            # 逐行落地，保留 <pre> 的换行结构
            lines = data.split("\n")
            for i, ln in enumerate(lines):
                if i:
                    self._flush()
                self._buf.append(ln)
            return
        self._buf.append(data)


def _clean(text: str) -> str:
    """压掉重复空行、行尾空白，统一标点空白。"""
    text = html_lib.unescape(text)
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in text.split("\n")]
    out: list[str] = []
    for ln in lines:
        if not ln:
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_from_html(raw_html: str, keep_alt_text: bool = True) -> str:
    parser = _TextExtractor(keep_alt_text=keep_alt_text)
    try:
        parser.feed(raw_html)
        parser.close()
    except Exception:  # 损坏的 HTML 很常见，截断即止，不要整批任务挂掉
        pass
    parser._flush()
    if not parser.parts:
        return ""

    best = max(w for w, _ in parser.parts)
    # 只保留权重 >= 0.6 * 最佳权重的段落：丢掉导航、侧栏、页脚
    kept = [t for w, t in parser.parts if w >= max(0.6 * best, 0.1)]
    body = "\n".join(kept)
    if _looks_like_boilerplate_only(body):
        return ""
    return _clean(body)


def _looks_like_boilerplate_only(text: str) -> bool:
    """只剩 cookie/版权/分享这类模板行 -> 判为抽取失败。"""
    if not text.strip():
        return True
    junk = re.compile(
        r"(we use cookies|accept (all )?cookies|all rights reserved|"
        r"share on facebook|follow us|subscribe to our newsletter|"
        r"privacy policy|terms of service|sign in|log in)",
        re.I,
    )
    lines = [ln for ln in text.split("\n") if len(ln.strip()) > 0]
    if not lines:
        return True
    junk_lines = sum(1 for ln in lines if junk.search(ln))
    words = len(text.split())
    # 全文很短、且一半以上的行都是模板 —— 这是一张空页面
    return words < 40 and junk_lines >= max(1, len(lines) * 0.5)


def extract_wet(record: str) -> str:
    """模拟 WET：Common Crawl 的 WET 已经是"文本"，但模板全在。

    现实里 WET 就是这种又脏又全的样子 —— 这里只做换行规整，
    用来量化"直接吃 WET"相对"重新抽取"差多少。
    """
    return _clean(record)


def extract_with_trafilatura(raw_html: str, url: str = "") -> str:
    try:
        import trafilatura  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "backend=trafilatura 需要先 `pip install trafilatura`"
        ) from exc
    out = trafilatura.extract(
        raw_html, url=url, include_comments=False, include_tables=True,
        favor_precision=True,
    )
    return _clean(out or "")


# --------------------------------------------------------------------------- #
# Stage 入口
# --------------------------------------------------------------------------- #
def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    back = cfg.extract.backend
    keep_alt = bool(cfg.extract.get("keep_alt_text", True))
    min_chars = int(cfg.extract.get("min_chars", 0))

    stats = StageStats(stage="extract")
    out: list[Doc] = []

    with Stopwatch() as sw:
        for doc in ds_in.iter_docs():
            stats.docs_in += 1
            raw = doc.get("raw_html") or doc.get("text") or ""
            stats.tokens_in += estimate_tokens(doc.get("text") or raw)

            url = doc.get("url", "")
            if back == "wet":
                text = extract_wet(raw)
            elif back == "trafilatura":
                text = extract_with_trafilatura(raw, url)
            else:
                text = extract_from_html(raw, keep_alt_text=keep_alt)

            if not text:
                stats.drop("extract_empty")
                continue
            if len(text) < min_chars:
                stats.drop("extract_too_short")
                continue

            new = dict(doc)
            new["text"] = text
            new.pop("raw_html", None)
            meta = dict(new.get("meta") or {})
            meta["extract_backend"] = back
            meta["chars"] = len(text)
            new["meta"] = meta
            new["id"] = doc.get("id") or text_sha1(text)[:16]
            out.append(new)
            stats.docs_out += 1
            stats.tokens_out += estimate_tokens(text)

    ds_out.write_docs(out)
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "backend": back,
        "keep_alt_text": keep_alt,
        "avg_chars": round(
            sum(len(d["text"]) for d in out) / len(out), 1
        ) if out else 0.0,
    }
    ds_out.write_stats(stats)
    return stats


def iter_extracted(cfg: Config, ds_in: Dataset) -> Iterator[Doc]:  # pragma: no cover
    """便捷函数：不落盘、直接拿到抽取结果（给 notebook 用）。"""
    for doc in ds_in.iter_docs():
        raw = doc.get("raw_html") or doc.get("text") or ""
        if cfg.extract.backend == "wet":
            text = extract_wet(raw)
        else:
            text = extract_from_html(raw, cfg.extract.get("keep_alt_text", True))
        if text:
            doc = dict(doc)
            doc["text"] = text
            yield doc
