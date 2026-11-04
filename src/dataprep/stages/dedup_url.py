"""Stage 2a · URL 级去重

PPT 第 6 页："Hash the URL, keep the latest version. Cheap, removes a huge chunk."
—— 三步去重里最便宜的一层，所以放在最前面。

注意 URL 归一化的细节，否则同一篇文章会因为 utm 参数不同而被当成新文档：

* 主机名小写、去掉默认端口、去掉 ``www.``
* 去掉 fragment（``#section``）
* 去掉 tracking 参数并排序剩余参数（参数顺序不该影响身份）
* 路径尾斜杠归一、连续斜杠合并
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ..config import Config
from ..io import Dataset, StageStats, Stopwatch, estimate_tokens

_DEFAULT_PORTS = {"http": "80", "https": "443"}

# 常见 tracking 参数：不剥掉它们，同一篇文章会被当成几十篇新文档
DEFAULT_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "igshid", "ref", "referrer", "spm", "from",
}


def normalize_url(url: str, strip_params=None) -> str:
    """返回 URL 的"身份键"。

    * 去掉 scheme（http/https 承载的是同一份内容）
    * 主机名小写、去 www.、去默认端口
    * 去 fragment、合并连续斜杠、去尾斜杠
    * 剥掉 tracking 参数并排序剩余参数（参数顺序不影响身份）
    """
    if not url:
        return ""
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = parts.port
    if port and str(port) == _DEFAULT_PORTS.get(parts.scheme.lower()):
        port = None
    netloc = f"{host}:{port}" if port else host

    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    drop = {p.lower() for p in (strip_params or DEFAULT_TRACKING_PARAMS)}
    pairs = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in drop
    ]
    query = urlencode(sorted(pairs))
    return urlunsplit(("", netloc, path, query, ""))


def _version_key(doc: dict, mode: str):
    meta = doc.get("meta") or {}
    crawl = str(meta.get("crawl") or meta.get("timestamp") or meta.get("date") or "")
    if mode == "longest":
        return (len(doc.get("text", "")), crawl)
    if mode == "first":
        return (0, _neg(crawl))
    return (1, crawl)  # latest


def _neg(s: str) -> tuple:
    """字符串取反，便于复用 max() 实现"保留最早"。"""
    return tuple(-ord(c) for c in s)


def run(cfg: Config, ds_in: Dataset, ds_out: Dataset) -> StageStats:
    stats = StageStats(stage="dedup_url")
    if not cfg.dedup_url.get("enabled", True):
        docs = list(ds_in.iter_docs())
        ds_out.write_docs(docs)
        stats.docs_in = stats.docs_out = len(docs)
        stats.tokens_in = stats.tokens_out = sum(
            estimate_tokens(d.get("text", "")) for d in docs
        )
        stats.details = {"skipped": True}
        ds_out.write_stats(stats)
        return stats

    strip_params = cfg.dedup_url.get("strip_params") or []
    keep_mode = cfg.dedup_url.get("keep", "latest")

    best: dict[str, dict] = {}
    order: list[str] = []
    with Stopwatch() as sw:
        for doc in ds_in.iter_docs():
            stats.docs_in += 1
            stats.tokens_in += estimate_tokens(doc.get("text", ""))
            key = normalize_url(doc.get("url", ""), strip_params)
            doc = dict(doc)
            doc["meta"] = {**(doc.get("meta") or {}), "url_key": key}
            if key not in best:
                best[key] = doc
                order.append(key)
                continue
            stats.drop("url_duplicate")
            if _version_key(doc, keep_mode) > _version_key(best[key], keep_mode):
                best[key] = doc

    out = [best[k] for k in order]
    ds_out.write_docs(out)
    stats.docs_out = len(out)
    stats.tokens_out = sum(estimate_tokens(d.get("text", "")) for d in out)
    stats.elapsed_s = round(sw.elapsed, 3)
    stats.details = {
        "unique_urls": len(best),
        "keep": keep_mode,
        "strip_params": list(strip_params),
    }
    ds_out.write_stats(stats)
    return stats
