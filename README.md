# data-preparation-pipeline

一个**可运行、可复现**的 LLM 预训练数据准备流水线，按 Stanford CS246 的
guest lecture *[Data Preparation for LLM Pretraining](https://web.stanford.edu/class/cs246/slides/20-guest.pdf)*
（Ruiyang Wang, Anthropic, 2026-03-12）实现——从原始网页一直到"可以直接喂给训练器"的 token 序列。

12 级流水线对应 PPT 第 3 页那张总图：

```
Raw Web → Text Extract → Dedup(url/doc/line) → LangID → Heuristic Filters
        → Decontaminate → Quality Distillation → Data Mix → Tokenizer
        → Pack (best-fit + FIM) → Stage Schedule
```

每一级都是独立 stage：输入上一级的 `docs.jsonl`，输出自己的目录 + `stats.json`，
所以任何一级都可以单独重跑、单独 diff、单独消融。

## 快速开始

```bash
pip install -e ".[eval,plot,dev]"     # 或 pip install -r requirements.txt

# 1. 生成一份"故意很脏"的合成语料（约 2200 篇，含重复/模板/垃圾/基准原题）
python -m dataprep.cli gen-sample --out data/sample

# 2. 跑完整流水线（笔记本上约 20 秒）并出漏斗报告
python -m dataprep.cli run -c configs/demo.yaml --clean --report

# 3. 看报告
open reports/funnel.md        # 或直接看 reports/funnel.png
```

其他命令：

```bash
python -m dataprep.cli stages                  # 列出 12 个阶段
python -m dataprep.cli run -c configs/demo.yaml --to dedup_doc   # 只跑到某一级
python -m dataprep.cli run -c configs/demo.yaml -s dedup_doc.bands=20  # 单参数消融
python -m dataprep.cli ablate                  # 启发式规则 leave-one-out（PPT 第 14 页）
python -m dataprep.cli bpe --worked-example    # 复现 PPT 第 25–26 页的 8 步合并
python -m dataprep.cli report --work work/demo # 从已有产物重新出报告
pytest                                         # 30 个测试
```

## Demo 结果（本次运行的真实数字）

输入 2,212 篇合成网页，最终 877 篇 / 29 万 token 进入打包：

| # | 阶段 | docs in → out | 留存 | 作用 |
|---:|---|---|---:|---|
| 1 | 文本抽取 | 2,212 → 2,172 | 98.2% | 丢掉纯模板空页；保留 `img alt`（公式常藏在这） |
| 2 | URL 去重 | 2,172 → 1,999 | 92.0% | 剥 utm 参数后识别同一 URL 的 3 个版本 |
| 3 | 文档去重 | 1,999 → 1,597 | 79.9% | 5-gram + MinHash(112) + LSH(14×8) + 传递闭包 |
| 4 | 行级去重 | 1,597 → 1,597 | 100%* | 删掉 1,912 行模板（cookie/导航），文档数不变 |
| 5 | 语言识别 | 1,597 → 1,394 | 87.3% | 字符 trigram NB，en/es/fr/de/zh |
| 6 | 启发式过滤 | 1,394 → 1,300 | 93.3% | Gopher 18 条 + C4 3 条 + Llama3 3 条 |
| 7 | 基准去污染 | 1,300 → 1,284 | 98.8% | 13-gram + LCS，抓出混进语料的"原题" |
| 8 | 质量蒸馏 | 1,284 → 898 | 69.9% | 教师 0–5 分 → 学生线性头，留出集相关系数 0.906 |
| 9 | 数据配比 | 898 → 877 | 97.7% | token 预算；math/code 上采样 ×2，multi 缺口如实报告 |
| 10 | BPE 分词器 | 877 → 877 | — | 词表 2K，5.3 字符/token，往返无损 |
| 11 | 打包 | 877 segment → 438 序列 | — | padding 浪费 **2.0%**（朴素逐篇 padding 是 51%）|
| 12 | 训练排程 | — | — | short-ctx → long-ctx → anneal（精选 20%，LR→0） |

\* 行级去重是唯一"文档数不变、token 数下降"的一级——它删的是文档内部的噪声。

完整数字见 [`reports/funnel.md`](reports/funnel.md)。

## 仓库结构

```
src/dataprep/
├── pipeline.py          # 12 级编排；每级 stats.json 落盘
├── report.py            # 漏斗报告（markdown + 图）
├── synth.py             # 合成"脏"语料：每类污染对应流水线某一级
├── config.py            # YAML 配置 + 命令行覆盖（实验即配置）
├── hashing.py           # 稳定 64 位哈希（跨进程可复现）
└── stages/
    ├── extract.py       # WET / 零依赖 HTML / trafilatura 三种后端
    ├── dedup_url.py     # URL 归一化 + 同 URL 保最新
    ├── minhash.py       # shingle、MinHash 签名、P=1-(1-s^r)^b
    ├── lsh.py           # banding 的 map/reduce 实现
    ├── unionfind.py     # 传递闭包
    ├── dedup_doc.py     # 把上面四个串成完整的文档级去重
    ├── dedup_line.py    # 分桶行级去重（Llama 3 口径）
    ├── langid.py        # fastText 档语言识别
    ├── heuristics.py    # Gopher 表 + C4 + Llama3，24 条声明式规则
    ├── decontaminate.py # 13-gram / 8-gram / n-gram+LCS
    ├── model_filter.py  # 教师→学生蒸馏（hashing trick + 线性回归）
    ├── mix.py           # token 预算配比、上采样、缺口报告
    ├── tokenizer.py     # 从零实现的 BPE（含 PPT worked example）
    ├── pack.py          # best-fit 装箱 + FIM + 文档边界
    └── schedule.py      # 分阶段训练 / 退火数据方案
```

## 与 PPT 的对照

逐页对照表见 [`docs/slides-map.md`](docs/slides-map.md)，包括：

- **严格对齐的部分**：MinHash/LSH 参数（5-gram、112 哈希、14×8）、
  LSH 命中概率曲线的四个数值、Gopher 规则表的全部阈值、
  BPE 第 25–26 页的 8 步合并序列（有专门测试逐行断言）。
- **两处刻意偏差及理由**：语言识别被提前到启发式之前（英文阈值套在
  其他语言上只会误杀）；教师分数值化为启发式合成（demo 跑不了 70B，
  但蒸馏链路与论文一致）。
- **规模对照**：demo 只把词表/序列长度/语料量缩小，算法参数不动。

## 扩展到真实语料

`configs/fineweb-like.yaml` 是按论文参数写的集群配置模板：
trafilatura 后端、30M 文档行级去重桶、460K 教师标注样本、15T token 预算、
Llama 3 配比（web 50 / math 25 / code 17 / multi 8）、128K 词表、8K→128K 分阶段。
把 `paths.raw` 指向 WARC/parquet 分片即可。

要点：`extract.backend=trafilatura` 需要额外安装；`stages/` 里的 map/reduce
接口（`lsh.map_bands` / `lsh.reduce_bands`）是无状态的，可以直接搬到 Spark。
