"""文本抽取 / URL 归一化 / 行级去重 / 启发式规则 / 去污染。"""

from dataprep.stages.dedup_url import normalize_url
from dataprep.stages.extract import extract_from_html
from dataprep.stages.heuristics import (
    GOPHER_DEFAULTS,
    compute_features,
    evaluate,
    make_thresholds,
)
from dataprep.stages.dedup_line import run as dedup_line_run
from dataprep.io import Dataset, write_jsonl
from dataprep.config import load_config


HTML_PAGE = """
<html><head><title>T</title><script>var x=1;</script></head><body>
<div class="site-nav">Home | About | Products | Blog | Contact</div>
<div class="cookie-banner">We use cookies to improve your experience. Accept | Decline</div>
<article class="post-content"><h1>Gravitational Waves</h1>
<p>The discovery of gravitational waves in 2015 confirmed a key prediction of general relativity.</p>
<p>The signal, detected by LIGO, matched theoretical models of two merging black holes.</p>
<img src="formula.png" alt="E = mc^2">
</article>
<aside class="sidebar">Related stories</aside>
<div class="footer">Copyright 2024 Example Inc. All Rights Reserved.</div>
</body></html>
"""


def test_extract_drops_boilerplate_keeps_body():
    text = extract_from_html(HTML_PAGE)
    assert "gravitational waves in 2015" in text
    assert "We use cookies" not in text
    assert "All Rights Reserved" not in text
    assert "Home | About" not in text
    # Llama 3 的做法：alt 文本要保留（公式常藏在这里）
    assert "[alt: E = mc^2]" in text


def test_extract_preserves_pre_newlines():
    html = "<html><body><pre>line one\nline two\nline three</pre></body></html>"
    text = extract_from_html(html)
    assert "line one" in text and "line two" in text
    assert len([l for l in text.split("\n") if l.strip()]) >= 3


def test_normalize_url_strips_tracking():
    a = normalize_url("https://WWW.Example.com/a/b?utm_source=x&id=3#top")
    b = normalize_url("http://example.com/a/b?id=3")
    assert a == b
    assert normalize_url("https://example.com/a/") == normalize_url("https://example.com/a")
    assert "utm_campaign" not in normalize_url(
        "https://example.com/x?utm_campaign=spring&v=2")


def _mkds(tmp_path, docs, name):
    d = Dataset(tmp_path / name, name).ensure()
    write_jsonl(d.docs_path, docs)
    return d


def test_line_dedup_removes_template_lines(tmp_path):
    docs = []
    for i in range(30):
        docs.append({
            "id": f"d{i}", "url": f"https://x.com/{i}",
            "text": (f"We use cookies to improve your experience on this site today.\n"
                     f"Article number {i} talks about the migration patterns of arctic "
                     f"terns across hemispheres.\n"
                     f"Document {i} also covers tide pools in the northern bays.\n"
                     f"It continues with folklore from coastal village {i}.\n"
                     f"It ends with a note on lighthouse keepers of region {i}."),
        })
    ds_in = _mkds(tmp_path, docs, "in")
    ds_out = Dataset(tmp_path / "out", "out")
    cfg = load_config(None)
    stats = dedup_line_run(cfg, ds_in, ds_out)
    assert stats.details["lines_removed"] >= 30
    out = list(ds_out.iter_docs())
    assert out, "正常文档不应该被丢掉"
    for d in out:
        assert "We use cookies" not in d["text"]


def test_gopher_rules_fire_on_garbage_and_pass_on_prose():
    garbage = ("buy now best price cheap discount offer limited time free shipping "
               ) * 12
    clean = ("The discovery of gravitational waves in 2015 confirmed a key "
             "prediction of general relativity, because the signal matched the "
             "theoretical models of two merging black holes. Researchers spent "
             "decades building the interferometer, and the result settled a question "
             "that Einstein himself had considered unresolved for over forty years. "
             "For example, the waveform amplitude directly encodes the chirp mass, "
             "which is why the measured value agrees with electromagnetic estimates. "
             "Note that the detector sensitivity improved by an order of magnitude "
             "between 2010 and 2015, therefore the same event would have been missed "
             "a decade earlier.") * 1
    th = make_thresholds(load_config(None))
    rules = __import__("dataprep.stages.heuristics", fromlist=["GOPHER_RULES"]).GOPHER_RULES
    hits_g = evaluate(compute_features(garbage), th, rules)
    hits_c = evaluate(compute_features(clean), th, rules)
    assert hits_g, "关键词堆砌应该被 Gopher 规则抓住"
    assert not hits_c, "正常散文应该全过"


def test_gopher_table_thresholds_match_slide():
    assert GOPHER_DEFAULTS["max_duplicate_line_fraction"] == 0.30
    assert GOPHER_DEFAULTS["max_top_2gram_fraction"] == 0.20
    assert GOPHER_DEFAULTS["max_dup_10gram_fraction"] == 0.10
