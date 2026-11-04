"""合成语料生成器 —— 让 demo 在没有网络、没有 FineWeb 的情况下也能跑出真实形状的漏斗。

刻意塞进去的"脏东西"，每一类都对应流水线里某一级要解决的问题：

===================  ==========================================================
污染类型              对应阶段 / PPT 页
===================  ==========================================================
导航/版权/cookie 行    文本抽取（第 4 页，WET ✘）与行级去重（第 12 页）
URL 只差 utm 参数      URL 级去重（第 6 页）
整篇复制到多个站        文档级去重 MinHash（第 7–11 页）
轻微改写的近似重复      文档级去重（Jaccard ~0.8）
关键词堆砌/无标点       Gopher 表（第 13 页）
base64 / 日志 dump     Llama 3 token 分布 KL（第 16 页）
lorem ipsum / 模板     C4 规则（第 14 页）
MMLU 原题             基准去污染（第 17 页）
西班牙语/法语/德语/中文  语言识别（第 18 页）
代码 / LaTeX 公式       数据配比 + FIM（第 21、29 页）
===================  ==========================================================
"""

from __future__ import annotations

import base64
import json
import random
from pathlib import Path

DOMAINS = {
    "physics": {
        "title": ["{a} of {b}", "Notes on {a}", "Why {a} Matters for {b}"],
        "words": ["momentum", "entropy", "photon", "lattice", "quantum", "vacuum",
                  "wavefunction", "spin", "relativity", "thermodynamic", "field",
                  "particle", "symmetry", "conservation"],
        "facts": [
            "The {w1} of a closed system is conserved unless an external {w2} acts on it.",
            "In 2015 the detection of gravitational waves confirmed a key prediction of general relativity, and the signal matched the models of two merging black holes.",
            "A {w1} measurement at finite temperature always includes contributions from the {w2} bath, which is why the two limits disagree.",
            "Careful calibration of the detector reduced the systematic error below one part in ten thousand.",
            "The experiment shows that the {w1} depends on the {w2} in a way that no classical model predicts.",
        ],
    },
    "history": {
        "title": ["A Short History of {a}", "The {a} Century", "Reading {a} Again"],
        "words": ["archive", "treaty", "merchant", "dynasty", "manuscript", "harbor",
                  "guild", "frontier", "reform", "chronicle", "envoy", "caravan"],
        "facts": [
            "The {w1} records from that decade are fragmentary, so historians rely on court correspondence and tax rolls.",
            "Trade along the {w1} route expanded quickly after the treaty, and the {w2} class grew richer than the landed nobility.",
            "Most accounts of the period were written decades later, which makes the chronology of the {w1} difficult to establish.",
            "A careful reading of the {w1} suggests the reform was less about ideology than about collecting revenue.",
            "The {w1} was not a single event but a slow rearrangement of obligations between the crown and the {w2}.",
        ],
    },
    "biology": {
        "title": ["How {a} Works", "{a} in the Cell", "Field Notes on {a}"],
        "words": ["protein", "membrane", "enzyme", "genome", "neuron", "receptor",
                  "metabolism", "transcription", "ribosome", "signal", "tissue",
                  "pathway"],
        "facts": [
            "The {w1} binds to the receptor and triggers a cascade that ends in transcription of the {w2} gene.",
            "Cells that lack the {w1} pathway die within hours under stress, which points to a protective role.",
            "Sequencing the {w1} of forty individuals revealed far more variation than the textbook model allowed.",
            "The enzyme works best at thirty-seven degrees, and its activity falls sharply outside that range.",
            "Researchers tracked the {w1} across three generations and found the pattern stable in every tissue sampled.",
        ],
    },
    "cooking": {
        "title": ["{a} at Home", "The {a} Recipe", "Cooking with {a}"],
        "words": ["dough", "oven", "butter", "yeast", "sauce", "roast", "flour",
                  "caramel", "stock", "herb", "pan", "salt"],
        "facts": [
            "Preheat the oven to three hundred fifty degrees and let the {w1} rest for twenty minutes before baking.",
            "The {w1} should smell nutty but not bitter; if it turns dark, the pan was too hot.",
            "Fold the {w1} gently so the air stays in, then bake until the center springs back.",
            "A pinch of {w1} at the end lifts the whole sauce without making it salty.",
            "Rest the {w1} on a rack rather than a plate, otherwise the bottom steams and goes soft.",
        ],
    },
    "economics": {
        "title": ["{a} and the Market", "Understanding {a}", "{a} in Practice"],
        "words": ["tariff", "supply", "credit", "inflation", "subsidy", "liquidity",
                  "demand", "contract", "yield", "inventory", "margin", "audit"],
        "facts": [
            "When the {w1} rises faster than wages, households cut discretionary spending first.",
            "The firm's {w1} improved after it renegotiated supplier contracts, though the gain was temporary.",
            "Economists disagree about whether the {w1} caused the slowdown or merely coincided with it.",
            "A higher {w1} usually reduces borrowing, but the effect lags by two or three quarters.",
            "The report notes that the {w1} series was revised twice, so the trend is less clear than headlines suggest.",
        ],
    },
    "astronomy": {
        "title": ["Watching {a}", "{a} Beyond the Solar System", "The {a} Survey"],
        "words": ["telescope", "orbit", "nebula", "spectrum", "comet", "galaxy",
                  "parallax", "exoplanet", "redshift", "aperture", "transit",
                  "magnitude"],
        "facts": [
            "The {w1} survey measured the brightness of forty thousand stars over six years.",
            "A transit across the {w1} dims the host star by a fraction of a percent, which is why the aperture matters.",
            "The spectrum shows absorption lines consistent with a cool atmosphere and a small {w1}.",
            "Because the {w1} is faint, observers stack many short exposures instead of one long one.",
            "The team confirmed the {w1} with a second instrument before publishing the orbit.",
        ],
    },
}

# 补充句式：单篇文档有 12–15 句，而 Gopher 的"重复 n-gram 覆盖率"是在文档内
# 统计的，所以每个领域至少要备 10 个句式，否则正常文章会被误判成模板垃圾。
EXTRA_FACTS = {
    "physics": [
        "A second run with a narrower {w1} reproduced the result, which rules out most instrumental artefacts.",
        "The theory predicts a small shift in the {w1}, and the measurement agrees within the stated uncertainty.",
        "Because the {w1} is conserved, any change in the {w2} must be balanced somewhere else in the system.",
        "The authors are careful to note that their {w1} model breaks down near the critical point.",
        "Students often confuse {w1} with {w2}, but the two quantities have different units and different symmetries.",
    ],
    "history": [
        "The {w1} was copied by hand at least four times, and no two copies agree on the date.",
        "Merchants kept their own {w1}, which is why we know more about prices than about politics.",
        "Later chroniclers flattened the story into a single cause, but the {w1} shows a messier picture.",
        "The {w1} reform was unpopular in the provinces and had to be enforced twice.",
        "Archaeologists found the {w1} sealed in a jar, which explains why the ink survived.",
    ],
    "biology": [
        "Knocking out the {w1} in mice produced a mild phenotype, suggesting the pathway has redundancy.",
        "The {w1} signal peaks twelve hours after stimulation and then decays quickly.",
        "Binding assays show the {w1} prefers a folded conformation over the linear sequence.",
        "The tissue samples were fixed within minutes, so the {w1} pattern reflects the living state.",
        "A second lab failed to replicate the {w1} result, and the disagreement is still unresolved.",
    ],
    "cooking": [
        "If the {w1} looks grainy, add a spoonful of water and whisk until it smooths out.",
        "The recipe scales badly: doubling the {w1} changes how the dough hydrates.",
        "Let the {w1} come to room temperature before you fold it into the batter.",
        "A dry pan gives a better sear on the {w1} than a crowded one.",
        "Taste the {w1} before seasoning; the reduction concentrates the salt already there.",
    ],
    "economics": [
        "The {w1} figure excludes seasonal workers, which flatters the headline number.",
        "Small firms felt the {w1} change first because they borrow at floating rates.",
        "The central bank watched the {w1} closely but ultimately held rates steady.",
        "A one percent move in the {w1} shifts the projected deficit by about two billion.",
        "Survey data and administrative data on the {w1} disagree, and neither is obviously wrong.",
    ],
    "astronomy": [
        "The {w1} was first catalogued as a star, and only later resolved into two sources.",
        "Atmospheric turbulence sets the practical limit on the {w1} measurement.",
        "The team released the {w1} light curve along with the reduction pipeline.",
        "A second transit would confirm the {w1}, but the window is years away.",
        "The {w1} sits just above the noise floor, so the detection is tentative.",
    ],
}
for _dom, _extra in EXTRA_FACTS.items():
    DOMAINS[_dom]["facts"].extend(_extra)

SOCIAL = [
    "Home | About | Products | Blog | Contact",
    "We use cookies to improve your experience. Accept | Decline",
    "Copyright © 2024 Example Inc. All Rights Reserved.",
    "Share on Facebook | Tweet | Share on LinkedIn",
    "Subscribe to our newsletter for weekly updates.",
    "This site uses cookies and similar technologies.",
]

SITES = ["example.com", "blog.example.org", "news.example.net",
         "archive.example.io", "notes.example.dev"]

# 正文内部的模板行（不是导航/页脚，抽取器删不掉）。
# 真实网页上这类"本文首发于…""关注我们…"的句子会在成千上万个页面里重复，
# 正是 PPT 第 12 页行级去重要处理的对象。
IN_BODY_DISCLAIMERS = [
    "This article was originally published on our sister site. Follow us for more updates.",
    "The views expressed in this column are those of the author and not of the publisher.",
    "If you enjoyed this piece, consider subscribing to our weekly digest for more.",
    "Editor's note: this piece was updated to correct an earlier version of the figures.",
    "Reporting for this story was supported by a grant from the open data foundation.",
]

NON_EN = {
    "es": [
        "El rápido zorro marrón salta sobre el perro perezoso mientras el sol se pone.",
        "Este es un ejemplo de texto en español escrito para distinguir idiomas.",
        "El modelo aprende de los datos y los resultados muestran una relación clara.",
        "La investigación sobre el clima ha avanzado mucho en la última década.",
        "Los datos recogidos por las estaciones meteorológicas permiten construir modelos más precisos.",
        "Muchos de estos registros se perdieron durante la guerra y solo quedan copias tardías.",
        "Los comerciantes llevaban sus propias cuentas, y por eso conocemos mejor los precios que la política.",
        "El experimento se repitió tres veces con el mismo resultado, lo que descarta un error de medición.",
    ],
    "fr": [
        "Le renard brun rapide saute par dessus le chien paresseux au coucher du soleil.",
        "Ceci est un exemple de texte en français écrit pour distinguer les langues.",
        "Le modèle apprend à partir des données et les résultats montrent une relation claire.",
        "Les chercheurs ont analysé plusieurs milliers de documents au cours de l'année.",
        "Les relevés des stations météorologiques permettent de construire des modèles plus précis.",
        "Beaucoup de ces archives ont brûlé, et il ne reste que des copies tardives.",
        "Les marchands tenaient leurs propres registres, ce qui explique pourquoi les prix sont mieux connus.",
        "L'expérience a été répétée trois fois avec le même résultat, ce qui écarte une erreur de mesure.",
    ],
    "de": [
        "Der schnelle braune Fuchs springt über den faulen Hund, während die Sonne untergeht.",
        "Dies ist ein Beispiel für deutschen Text, der geschrieben wurde, um Sprachen zu unterscheiden.",
        "Das Modell lernt aus Daten und die Ergebnisse zeigen einen klaren Zusammenhang.",
        "Die Forscher haben im letzten Jahr mehrere tausend Dokumente untersucht.",
        "Die Messungen der Wetterstationen erlauben genauere Modelle als früher.",
        "Viele dieser Akten verbrannten, und es blieben nur späte Abschriften übrig.",
        "Die Händler führten eigene Bücher, deshalb wissen wir über Preise besser Bescheid als über Politik.",
        "Der Versuch wurde dreimal mit demselben Ergebnis wiederholt, was einen Messfehler ausschließt.",
    ],
    "zh": [
        "快速棕色狐狸在日落时跳过懒狗。",
        "这是一段用于区分语言的中文示例文本。",
        "模型从数据中学习，结果表明训练语料的规模与输出质量之间存在明显关系。",
        "研究者去年分析了几千份文档，试图理解语言如何随时间演变。",
        "气象站的观测记录使得更精确的气候模型成为可能。",
        "许多档案在战火中烧毁，只剩下较晚的抄本可供比对。",
        "商人保留了自己的账簿，因此我们对价格的了解多于对政治的了解。",
        "同一实验重复了三次，结果一致，可以排除测量误差。",
    ],
}

CODE_TEMPLATE = '''# {module}.py -- {purpose}
import {imp}
from collections import OrderedDict


def {fn1}(items, limit={lim}):
    """{doc1}"""
    out = []
    for item in items:
        if item.score >= limit:
            out.append(item)
    return out


def {fn2}(values):
    """{doc2}"""
    total = sum(values)
    if total == 0:
        return 0.0
    return sum(v * v for v in values) / total


class {cls}:
    """{doc3}"""

    def __init__(self, capacity={cap}):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return None
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.popitem(last=False)
        self.data[key] = value
'''

MATH_TEMPLATE = r'''# {topic} (note {num})

We consider a dataset $D = \{{(x_i, y_i)\}}_{{i=1}}^{{{n}}}$ and minimize
$$\mathcal{{L}}(\theta) = \frac{{1}}{{{n}}}\sum_{{i=1}}^{{{n}}} \ell(f_\theta(x_i), y_i) + {lam} \|\theta\|_2^2.$$
Taking the gradient and setting it to zero gives the closed form
$\hat{{\theta}} = (X^\top X + {lam} I)^{{-1}} X^\top y$. The estimator is unbiased when
$\lambda = 0$ and $X$ has full column rank.

Lemma {k}. For any random variable $X$ with finite variance,
$\mathrm{{Var}}(X) = \mathbb{{E}}[X^2] - (\mathbb{{E}}[X])^2$.
Proof. Expand $\mathbb{{E}}[(X - \mu)^2]$ and use linearity of expectation.

The attention score is
$\alpha_{{ij}} = \frac{{\exp(q_i^\top k_j / \sqrt{{{dim}}})}}{{\sum_{{l}} \exp(q_i^\top k_l / \sqrt{{{dim}}})}}$,
so both time and memory grow as $O(n^2 d)$ in the sequence length $n$.

Corollary {k}. If the spectrum of $X^\top X$ decays as $i^{{-{alpha}}}$, the effective
sample size needed for a fixed error scales like ${n}^{{{alpha}/({alpha}+1)}}$.
'''

SPAM_WORDS = ["cheap", "best", "offer", "deal", "free", "now", "discount",
              "limited", "exclusive", "guaranteed"]

CODE_SNIPPETS = [
    '''def merge_intervals(intervals):
    """Merge overlapping intervals, assuming input sorted by start."""
    if not intervals:
        return []
    out = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out''',
    '''def build_index(docs, n=5):
    index = {}
    for doc_id, text in docs.items():
        tokens = text.split()
        for i in range(len(tokens) - n + 1):
            key = " ".join(tokens[i:i + n])
            index.setdefault(key, []).append(doc_id)
    return index''',
    '''class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return None
        self.data.move_to_end(key)
        return self.data[key]''',
    '''async function fetchAll(urls, limit = 4) {
  const results = [];
  for (let i = 0; i < urls.length; i += limit) {
    const batch = urls.slice(i, i + limit);
    const out = await Promise.all(batch.map((u) => fetch(u).then((r) => r.json())));
    results.push(...out);
  }
  return results;
}''',
]

MATH_SNIPPETS = [
    r"""Given a dataset $D = \{(x_i, y_i)\}_{i=1}^{n}$, we minimize
$$\mathcal{L}(\theta) = \frac{1}{n}\sum_{i=1}^{n} \ell(f_\theta(x_i), y_i) + \lambda \|\theta\|_2^2.$$
Taking the gradient and setting it to zero gives the closed form
$\hat{\theta} = (X^\top X + \lambda I)^{-1} X^\top y$.
Theorem: the estimator is unbiased when $\lambda = 0$ and $X$ has full column rank.""",
    r"""Lemma. For any random variable $X$ with finite variance,
$\mathrm{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$.
Proof. Expand $\mathbb{E}[(X - \mu)^2]$ and use linearity of expectation.""",
    r"""The attention score is $\alpha_{ij} = \frac{\exp(q_i^\top k_j / \sqrt{d})}{\sum_{l} \exp(q_i^\top k_l / \sqrt{d})}$.
Because the softmax denominator sums over the whole sequence, the cost grows as $O(n^2 d)$.""",
]

SPAM_TAIL = [
    "best price cheap discount offer limited time free shipping buy now click here",
    "casino viagra cialis porn escort xxx nude",
    "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor",
]


def _sentence(rng: random.Random, domain: str, used_tpl: set[int], used_text: set[str]) -> str | None:
    """生成一句，保证同一模板在一篇文档里只用一次。

    这一条不是凑数：Gopher 的"重复 n-gram 覆盖率"是在**文档内**统计的，
    如果合成语料反复用同一个句式，正常文章也会被判成模板垃圾。
    真实网页不会这样，所以生成器必须保证句法多样性。
    """
    d = DOMAINS[domain]
    idxs = [i for i in range(len(d["facts"])) if (domain, i) not in used_tpl]
    if not idxs:
        return None
    i = rng.choice(idxs)
    used_tpl.add((domain, i))
    for _ in range(6):
        s = d["facts"][i].format(w1=rng.choice(d["words"]), w2=rng.choice(d["words"]))
        if s not in used_text:
            used_text.add(s)
            return s
    return None


def _paragraph(rng: random.Random, domain: str, n_sent: int,
               used_tpl: set, used_text: set) -> str:
    out: list[str] = []
    # 65% 顺着本文主题，35% 掺一点别的领域（真实网页常这样跑题）
    for _ in range(n_sent * 6):
        if len(out) >= n_sent:
            break
        dom = domain if rng.random() < 0.65 else rng.choice(list(DOMAINS))
        s = _sentence(rng, dom, used_tpl, used_text)
        if s:
            out.append(s)
    return " ".join(out)


def _article(rng: random.Random, domain: str, n_para: int = 3) -> str:
    title = rng.choice(DOMAINS[domain]["title"]).format(
        a=rng.choice(DOMAINS[domain]["words"]).title(),
        b=rng.choice(DOMAINS[domain]["words"]),
    )
    used_tpl: set = set()
    used_text: set = set()
    paras = []
    for _ in range(n_para):
        p = _paragraph(rng, domain, rng.randint(4, 5), used_tpl, used_text)
        if p:
            paras.append(p)
    return title + "\n\n" + "\n\n".join(paras)


def _wrap_html(title: str, body: str, rng: random.Random, with_nav=True) -> str:
    nav = f'<div class="site-nav">{rng.choice(SOCIAL)}</div>' if with_nav else ""
    cookie = f'<div class="cookie-banner">{rng.choice(SOCIAL[:2])}</div>' if with_nav else ""
    footer = f'<div class="footer">{rng.choice(SOCIAL[2:])}</div>' if with_nav else ""
    paras = "".join(
        f"<p>{p.strip()}</p>" for p in body.split("\n\n") if p.strip()
    )
    if with_nav:
        paras += f'<p class="meta">{rng.choice(IN_BODY_DISCLAIMERS)}</p>'
    head = f"<h1>{title}</h1>" if title else ""
    return (
        "<html><head><title>{t}</title>"
        "<script>window.dataLayer=window.dataLayer||[];</script>"
        "<style>.post-content{{max-width:720px}}</style></head><body>"
        "{nav}{cookie}<article class=\"post-content\">{head}{paras}</article>"
        "<aside class=\"sidebar\"><h3>Related</h3><ul><li>More stories</li></ul></aside>"
        "{footer}</body></html>"
    ).format(t=title, nav=nav, cookie=cookie, head=head, paras=paras, footer=footer)


def _mutate(text: str, rng: random.Random, n_edits: int = 4) -> str:
    """制造近似重复：改几个词、偶尔删一句。Jaccard 大约落在 0.80~0.92。

    编辑幅度要控制好：改太狠就掉到 0.75 阈值以下，那就不叫"近似重复"了，
    而是一篇新文章 —— 这时候去重不该抓它。
    """
    words = text.split()
    for _ in range(n_edits):
        if not words:
            break
        i = rng.randrange(len(words))
        words[i] = words[i].capitalize() if rng.random() < 0.5 else words[i].lower()
    sents = " ".join(words).split(". ")
    if rng.random() < 0.25 and len(sents) > 4:
        sents.pop(rng.randrange(len(sents)))
    return ". ".join(sents)


def generate(out_dir: str | Path, n_clean: int = 1200, seed: int = 42) -> dict:
    """生成 raw 语料 + benchmark 集，返回统计。"""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    bench_dir = out_dir / "benchmarks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    counter = 0

    def add(url: str, html: str, crawl: str, site: str, category: str | None = None,
            tag: str = "") -> str:
        nonlocal counter
        counter += 1
        rid = f"d{counter:05d}"
        records.append({
            "id": rid,
            "url": url,
            "raw_html": html,
            "meta": {"crawl": crawl, "site": site, "synth": tag,
                     **({"category": category} if category else {})},
        })
        return rid

    domains = list(DOMAINS)
    clean_pool: list[tuple[str, str]] = []  # (title, body)

    # ---------- 1. 正常文章 ----------
    for _ in range(n_clean):
        dom = rng.choice(domains)
        body = _article(rng, dom, n_para=rng.randint(2, 4))
        title, _, rest = body.partition("\n\n")
        clean_pool.append((title, rest))
        site = rng.choice(SITES)
        crawl = f"2024-{rng.randint(1, 12):02d}"
        add(f"https://{site}/article/{rng.randint(1000, 9999)}",
            _wrap_html(title, rest, rng), crawl, site, "web", "clean")

    # ---------- 2. 精确 / 近似重复（跨站转载） ----------
    for _ in range(220):
        title, body = rng.choice(clean_pool)
        near = rng.random() < 0.6
        content = _mutate(body, rng, n_edits=rng.randint(2, 5)) if near else body
        site = rng.choice(SITES)
        crawl = f"2024-{rng.randint(6, 12):02d}"
        add(f"https://{site}/mirror/{rng.randint(1000, 9999)}",
            _wrap_html(title, content, rng), crawl, site, "web",
            "near_dup" if near else "exact_dup")

    # ---------- 3. 同一 URL 的多个版本（只差 utm 参数） ----------
    for _ in range(80):
        title, body = rng.choice(clean_pool)
        site = rng.choice(SITES)
        path = f"/post/{rng.randint(1000, 9999)}"
        for k, month in enumerate(("2024-03", "2024-07", "2024-11")):
            # 三个版本只差 tracking 参数 —— URL 归一化之后应该被识别成同一篇
            suffix = "" if k == 0 else (
                f"?utm_source=newsletter{k}&utm_medium=email&utm_campaign=spring{k}"
            )
            add(f"https://{site}{path}{suffix}",
                _wrap_html(title, body + (f" Update {k}." if k else ""), rng),
                month, site, "web", "url_version")

    # ---------- 4. 关键词堆砌 / 无标点 / 模板 ----------
    # 每篇都掺入唯一编号，避免它们在去重阶段互相吃掉 —— 我们要的是让
    # 启发式过滤器来抓它们，而不是被 dedup 顺手带走。
    for i in range(160):
        kind = i % 4
        if kind == 0:
            body = " ".join(rng.choice(SPAM_TAIL).split() * 12) + f" ref {i:04d}x"
        elif kind == 1:
            words = [rng.choice(SPAM_WORDS) for _ in range(120)]
            words[rng.randrange(len(words))] = f"item{i:04d}"
            body = " ".join(words)
        elif kind == 2:
            body = ("lorem ipsum dolor sit amet consectetur adipiscing elit " * 12
                    + f"sec{i:04d}")
        else:
            blob = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(600))).decode()
            body = f"data{i:04d}: " + blob
        site = f"spam{i % 7}.example.biz"
        add(f"https://{site}/p/{i}", _wrap_html("Sponsored", body, rng),
            f"2024-{rng.randint(1, 12):02d}", site, "web", "spam")

    # ---------- 5. 日志 dump（token 分布 KL 要抓的） ----------
    for i in range(60):
        lines = []
        for _ in range(rng.randint(30, 60)):
            lines.append(
                f"2024-03-{rng.randint(10, 28)} {rng.randint(0, 23):02d}:"
                f"{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d} "
                f"[{'INFO' if rng.random() < .8 else 'ERROR'}] "
                f"req_id={rng.getrandbits(48):012x} latency={rng.randint(1, 900)}ms "
                f"status={rng.choice([200, 200, 200, 404, 500])}"
            )
        body = "\n".join(lines)
        site = "logs.example.dev"
        html = ("<html><body><article class='log'><pre>"
                + body.replace("&", "&amp;").replace("<", "&lt;")
                + "</pre></article></body></html>")
        add(f"https://{site}/d/{i}", html,
            f"2024-{rng.randint(1, 12):02d}", site, "web", "logdump")

    # ---------- 6. 非英文 ----------
    for lang, pool in NON_EN.items():
        for i in range(40):
            # 每个语言 8 句里随机取 5 句、打乱顺序，再加唯一编号
            picked = rng.sample(pool, k=min(5, len(pool)))
            rng.shuffle(picked)
            body = " ".join(picked) + f" ({lang}-{i:02d})"
            site = f"{lang}.example.org"
            add(f"https://{site}/a/{i}", _wrap_html("", body, rng, with_nav=False),
                f"2024-{rng.randint(1, 12):02d}", site, "web", f"lang:{lang}")

    # ---------- 7. 代码 ----------
    code_names = ["cache", "index", "parser", "router", "sched", "store", "graph",
                  "queue", "lexer", "tokenizer", "encoder", "loader"]
    for i in range(48):
        name = f"{rng.choice(code_names)}_{i}"
        body = CODE_TEMPLATE.format(
            module=name,
            purpose=rng.choice(["small utilities used by the indexer",
                                "helpers for the ingestion pipeline",
                                "data structures used in the scheduler"]),
            imp=rng.choice(["json", "os", "re", "math", "typing"]),
            fn1=f"filter_{i}", fn2=f"norm_{i}", cls=f"Cache{i}",
            doc1=rng.choice(["Keep items above a score threshold.",
                             "Return only the records that pass the cut.",
                             "Filter a batch by its score."]),
            doc2=rng.choice(["Return the mean square of the values.",
                             "Compute a stable normalisation term.",
                             "Second moment of the batch."]),
            doc3=rng.choice(["A bounded LRU cache.", "Fixed-size cache with eviction.",
                             "Small LRU used by the loader."]),
            lim=rng.choice([10, 20, 50, 100]),
            cap=rng.choice([32, 64, 128, 256]),
        )
        # 真实语料里代码几乎总是裹在说明文字里（博客/文档/issue）。
        # 这里也加两段散文，一是更真实，二是避免 48 篇代码文档因为模板相同
        # 在 MinHash 眼里变成同一篇。
        intro = _paragraph(rng, rng.choice(["economics", "physics", "biology"]), 2, set(), set())
        outro = _paragraph(rng, rng.choice(["physics", "astronomy"]), 2, set(), set())
        site = "code.example.dev"
        html = (
            "<html><body><article class='post'>"
            f"<h1>{name}</h1><p>{intro}</p>"
            "<pre>" + body.replace("<", "&lt;").replace("&", "&amp;") + "</pre>"
            f"<p>{outro}</p></article></body></html>"
        )
        add(f"https://{site}/s/{i}", html,
            f"2024-{rng.randint(1, 12):02d}", site, "code", "code")

    # ---------- 8. 数学 ----------
    for i in range(48):
        body = MATH_TEMPLATE.format(
            topic=rng.choice(["Ridge regression", "Variance identity",
                              "Attention cost", "Spectral decay"]),
            num=f"{i:03d}",
            n=rng.choice([64, 128, 256, 512]),
            lam=rng.choice(["\\lambda", "0.01", "0.1", "1.0"]),
            k=rng.randint(1, 9),
            dim=rng.choice([32, 64, 128, 768]),
            alpha=rng.choice(["1", "2", "3"]),
        )
        site = "math.example.edu"
        intro = _paragraph(rng, rng.choice(["physics", "economics"]), 2, set(), set())
        html = (
            "<html><body><article class='note'>"
            f"<h1>Note {i:03d}</h1><p>{intro}</p>"
            "<p>" + body.replace("<", "&lt;") + "</p>"
            "</article></body></html>"
        )
        add(f"https://{site}/n/{i}", html,
            f"2024-{rng.randint(1, 12):02d}", site, "math", "math")

    # ---------- 9. 空页 / 只有模板 ----------
    for i in range(40):
        site = "empty.example.com"
        add(f"https://{site}/e/{i}",
            "<html><body><div class='nav'>Home | About</div>"
            "<div class='cookie'>We use cookies to improve your experience. Accept | Decline</div>"
            "<div class='footer'>Copyright © 2024 Example Inc. All Rights Reserved.</div>"
            "</body></html>",
            f"2024-{rng.randint(1, 12):02d}", site, "web", "empty")

    # ---------- 10. 基准污染（MMLU 原题混进网页） ----------
    mmlu = _make_mmlu(rng, 24)
    gsm = _make_gsm8k(rng, 12)
    for i, item in enumerate(mmlu + gsm):
        # 排成"题目 / 选项 / 答案"三行，每行都以标点收尾 —— 否则会被 C4 的
        # 行尾标点规则提前干掉，就去不到去污染那一级了
        qtext = (f"Question: {item['question']}\n\n"
                 + (f"Choices: {'; '.join(item['choices'])}.\n\n" if item["choices"] else "")
                 + f"Correct answer: {item['answer']}.")
        body = (
            "Practice questions for the exam.\n\n" + qtext +
            "\n\n" + _paragraph(rng, rng.choice(list(DOMAINS)), 3, set(), set())
        )
        site = "exam-prep.example.net"
        add(f"https://{site}/q/{i}", _wrap_html("Practice Set", body, rng),
            f"2024-{rng.randint(1, 12):02d}", site, "web", "contaminated")

    rng.shuffle(records)

    with open(raw_dir / "docs.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(bench_dir / "mmlu_mini.jsonl", "w", encoding="utf-8") as fh:
        for item in mmlu:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(bench_dir / "gsm8k_mini.jsonl", "w", encoding="utf-8") as fh:
        for item in gsm:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "raw_docs": len(records),
        "benchmarks": {"mmlu_mini": len(mmlu), "gsm8k_mini": len(gsm)},
        "by_tag": {},
    }
    for r in records:
        tag = (r.get("meta") or {}).get("synth", "?")
        summary["by_tag"][tag] = summary["by_tag"].get(tag, 0) + 1
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def _make_mmlu(rng: random.Random, n: int) -> list[dict]:
    topics = [
        ("What is the derivative of x^2 with respect to x?", ["2x", "x", "x^2", "2"], "2x"),
        ("Which organ produces insulin?", ["Liver", "Pancreas", "Kidney", "Spleen"], "Pancreas"),
        ("The Treaty of Westphalia was signed in which year?",
         ["1618", "1648", "1713", "1789"], "1648"),
        ("What is the time complexity of binary search on a sorted array of n elements?",
         ["O(1)", "O(log n)", "O(n)", "O(n log n)"], "O(log n)"),
        ("Which particle carries the electromagnetic force?",
         ["Gluon", "Photon", "Neutrino", "Muon"], "Photon"),
        ("In economics, opportunity cost refers to",
         ["the money paid for a good", "the value of the next best alternative forgone",
          "the total cost of production", "the marginal tax rate"],
         "the value of the next best alternative forgone"),
    ]
    out = []
    for i in range(n):
        q, choices, ans = topics[i % len(topics)]
        out.append({"id": f"mmlu-{i}", "subject": "mixed", "question": q,
                    "choices": choices, "answer": ans})
    return out


def _make_gsm8k(rng: random.Random, n: int) -> list[dict]:
    out = []
    for i in range(n):
        a = rng.randint(10, 90)
        b = rng.randint(2, 9)
        out.append({
            "id": f"gsm-{i}",
            "question": f"A store had {a} apples and sold {b} boxes with "
                        f"{rng.randint(3, 12)} apples each. How many apples remain?",
            "choices": [],
            "answer": str(a - b * 4),
        })
    return out
