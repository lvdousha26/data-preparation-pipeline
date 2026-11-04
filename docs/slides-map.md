# 与 Stanford CS246 Guest Lecture 的逐页对照

> 源：[Data Preparation for LLM Pretraining](https://web.stanford.edu/class/cs246/slides/20-guest.pdf)
> （Ruiyang Wang, MTS @ Anthropic, Stanford CS246, 2026-03-12）。
> 本仓库不收录 PDF 原文，请从上面的链接获取；下表说明每一页对应的代码与测试。

流水线总图（PPT 第 2–3 页）：

```
Raw Web (CC) → Text Extract → Dedup → Heuristic Filters → Model Filters
             → Data Mix → Tokenizer → Pack & Format → Ready to train
```

| PPT 页 | 内容 | 本仓库实现 | 测试 |
|---|---|---|---|
| 2–3 | 全景图：8 级流水线；每家 lab 都收敛到这个序列 | `pipeline.py` 的 `STAGES` 列表 | 端到端 `dataprep run` |
| 4 | WET ✘ / WARC + trafilatura ✔；Llama 3 自研解析器保留 img alt；Qwen 用 VL 模型 OCR PDF | `stages/extract.py`：`wet` / `html`（零依赖）/ `trafilatura` 三种 backend，保留 `[alt: …]` | `test_extract_drops_boilerplate_keeps_body` |
| 5 | 去重规模：单 dump ~22% 重复，跨 91 个 dump ~90%（DeepSeek V1 Table 1） | `dedup_doc` 的 `stats.details` | — |
| 6 | 三级去重：URL / 文档 / 行级 | `dedup_url.py`、`dedup_doc.py`、`dedup_line.py` | `test_normalize_url_strips_tracking`、`test_line_dedup_removes_template_lines` |
| 7 | MinHash 配置卡：5-gram、112 哈希、14×8 bands、~75% Jaccard、传递闭包 | `stages/minhash.py::MinHashConfig`，`dedup_doc.run` | `test_minhash_config_consistency` |
| 8 | Shingling + MinHash 签名（448 B/文档）；Pr[sig 相等]=Jaccard | `minhash.py::shingles/signature` | `test_shingles_slide_example`、`test_signature_estimates_jaccard` |
| 9 | P(candidate)=1-(1-s^r)^b；FineWeb 0.70→56%、0.75→77%、0.80→92%、0.85→98.8% | `minhash.match_probability`，报告自动带出这条曲线 | `test_match_probability_matches_slide`（数值逐一对齐） |
| 10 | LSH banding 的 MapReduce 伪代码：emit((band,hash),doc) → 组内配对 | `stages/lsh.py::map_bands/reduce_bands/LocalExecutor` | `test_executor_counts_map_outputs` |
| 11 | 传递闭包：候选对直接进 Union-Find，每簇随机留一篇 | `stages/unionfind.py`，`dedup_doc.run` 的 keep 策略 | `test_unionfind_transitive_closure` |
| 12 | 行级去重：30M 文档一个桶，行出现 >6 次删掉 | `dedup_line.py`（demo 缩小桶到 500） | `test_line_dedup_removes_template_lines` |
| 13 | Gopher 规则表（重复行/段落、top-n-gram、重复 n-gram、词数、词长…） | `heuristics.py::GOPHER_DEFAULTS`（数值原样录入） | `test_gopher_table_thresholds_match_slide` |
| 14 | C4 规则消融：不是每条规则都有用 | `dataprep ablate`（leave-one-out） | — |
| 15 | 如何开发新启发式：两份数据 → 统计 → 直方图 → 定阈值 | 规则声明式设计 + `ablate` 命令；`heuristics_filter` 的 `stats.details.metric_means` | — |
| 16 | Llama 3 增补：dup n-gram 覆盖、dirty word、token 分布 KL | `heuristics.py::LLAMA3_RULES`，`kl_divergence` | — |
| 17 | 基准去污染：13-gram（GPT-3/Llama 2）、8-gram（Llama 3）、n-gram+LCS（Qwen） | `stages/decontaminate.py`（三种口径全实现） | `test_ngram_detection` |
| 18 | Llama 3 模型级联：fastText（~1M）→ DistilRoBERTa（82M） | `stages/langid.py`（字符 trigram NB + 脚本检测）+ `model_filter.py` | — |
| 19 | FineWeb-Edu：46 万样本 → 70B 打 0–5 分 → 便宜学生 → 全量推断 ≥3 | `model_filter.py`：教师 `composite`、学生 `LinearStudent`（hashing trick + 线性回归） | — |
| 20 | 漏斗：便宜在前、贵在后；成本即优化目标 | 12 级顺序即漏斗；`reports/funnel.md` | — |
| 21 | 数据配比：Llama 3 / Qwen / DeepSeek 的真实比例；scaling law 扫配比 | `stages/mix.py`；论文比例在 `configs/fineweb-like.yaml` | — |
| 22–24 | 为什么要分词；encode→模型→decode 闭环；预分词正则 | `stages/tokenizer.py::pretokenize` | — |
| 25–26 | BPE 算法 + 8 步 merge 完整示例（`_l o w / _l o w e s t / _n e w e r / _w i d e r`） | `tokenizer.py::train_worked_example` | `test_worked_example_merge_sequence`（逐行对齐） |
| 27 | 各家词表：GPT-2 50K → Llama 3 128K → Gemma 256K | `configs/fineweb-like.yaml` 里 vocab_size=128256 | — |
| 28 | Best-fit bin packing（DeepSeek V3） | `stages/pack.py::best_fit_pack`，报告对比 padding 浪费 | `test_best_fit_packs_tight` |
| 29 | FIM：`<fim_begin> A <fim_hole> C <fim_end> B <eos>`，约 10% token | `pack.py::apply_fim`，`pack.fim_rate` | `test_fim_structure` |
| 30 | 分阶段训练与退火：short ctx → long ctx → anneal（curated，LR→0） | `stages/schedule.py`，产出 `schedule.json` + `train_plan.md` | — |
| 31 | 三条 takeaway：质量>数量；每步都是 tradeoff；这是工程不是科学 | 各级 stats 全部落盘，消融即重跑 | — |

## 本仓库的两处刻意偏差（以及为什么）

1. **语言识别被提前**。PPT 第 20 页的漏斗里 fastText 在启发式之后，但那张图
   假设只有一条英文流水线。Gopher/C4 的阈值都是按英文调的，直接套到
   西语/中文上只会误杀；而语言识别又是最便宜的一级。所以本仓库把
   `langid` 放在启发式之前，并在 `stages/langid.py` 的 docstring 里写明理由。
2. **教师分数值化了"教育价值"**。FineWeb-Edu 的教师是 70B 模型；demo 跑不了
   70B，`_quality_proxy` 用"解释性连接词 / 定义句式 / 数字密度 − 促销词"合成
   0–5 分。**蒸馏链路本身**（贵标注小样本 → 便宜学生 → 全量推断）与论文一致，
   换成真 LLM 只需要替换一个函数。

## 规模对照

| 参数 | PPT / FineWeb | 本仓库 demo |
|---|---|---|
| shingle | 5-gram（词级） | 5-gram（同） |
| 哈希函数 | 112 | 112（同） |
| LSH bands | 14 × 8 | 14 × 8（同） |
| 行级去重桶 | 30M 文档 | 500 文档 |
| 词表 | 128K–256K | 2K |
| 序列长度 | 8K–128K | 512 |
| 语料 | 15T token | ~22 万 token 合成语料 |
