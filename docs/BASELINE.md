# SciWeft 正式实验基线（BASELINE）

冻结日期：**2026-12-29** · 基线代码：`origin/main` = **`c54a235`**（PR#3 合并后；其父 `8c23422` = PR#3 的 7 个提交 + 入口一致性回归测试）

仓库：<https://github.com/cyh710/SciWeft>

> 证据规则：本文件只记录在**仓库代码 / 配置 / 本地数据 / 本地预测文件**中实际核对过的内容。
> 标记约定：**【实测】** = 本次（或此前本地）实际重算/复现过；**【声档】** = 仅有作者文档或提交说明记载、仓库内无预测可复核。

---

## 1. Git 与版本

| 项 | 值 |
|---|---|
| 基线 commit | `c54a235`（docs: 修正 EXPERIMENTS/README 实验口径） |
| PR#3 合并点 | `8c23422`（PR#3 HEAD `09761e0` + 回归测试提交）；其祖先进 `2831d46`（公开快照） |
| 分支/工作树 | 正式基线分支：`docs/research-baseline`（本文件所在）；实验分支应自 `c54a235` 派生 |
| 历史实验代码线 | 本地私有 `main`（2026-10-25 → 10-28，未经公开推送），关键 commit 见 §8 |

## 2. 数据版本（快照 2026-10-25）

相关文件 sha256 前 16 位（本地 `data/`，不入库）：`metadata.csv b54eb64f77474934` · `train_QA.csv 9cbc25a9cb6133e1` · `test_Q.csv 26038b21cb09588a` · `chunks.jsonl 203e6fbd623b233f` · `split.csv c4a95c957b47fb1b` · `manifest.json 7d4bee480cc4652a`

| 项 | 值 | 证据 |
|---|---|---|
| 语料 | **122 篇**（paper 114 / report 8；peer_reviewed: yes 29 / preprint 85 / no 8） | `data/raw/metadata.csv`【实测】 |
| 语料抓取 | `manifest.json` snapshot_date=2026-10-25，122/122 status=ok，118 篇带 sha256（4 篇补抓） | `data/processed/manifest.json`【实测】 |
| Chunk | **2868**，覆盖 **122/122** 篇；词数 min 53 / median 500 / max 500 | `data/processed/chunks.jsonl`【实测】 |
| 标注题 | **245**（题型多标签：Quote 194 / Table 38 / Figure 17 / Math 25 / is_NA 5 / CrossPaper 19 / Reconcile 11；布尔 gold `0`:33, `1`:17 = 50 题） | `data/raw/train_QA.csv`【实测】 |
| 测试题 | **317**，`answer_unit` 317/317 已给定 | `data/raw/test_Q.csv`【实测】 |
| dev/train 划分 | **train 195 / dev 50**（seed=42，按题型分层：Quote 33 / Table 6 / Math 5 / Figure 3 / CrossPaper 1 / Reconcile 1 / is_NA 1）；交集为空、并集=245 | `data/processed/split.csv`、`src/eval/split.py`【实测】 |
| **49 题 dev** | dev 50 中 **有 gold 引用的 49 题**（另 1 题为 is_NA）→ 检索评价用 | 【实测】 |
| **50 题 DeepSeek dev** | 即同一 dev 50 题（含 1 道 is_NA）——无独立划分 | 同上【实测】 |

### 2.1 train/dev 划分规则与复现（唯一口径）

实现：`src/eval/split.py`（`make_split` / `primary_type`），冻结产物 `data/processed/split.csv`（**不入库**，按下面命令重建，sha256 前 16 位必须等于 `c4a95c957b47fb1b`）。

1. **划分对象**：仅 `data/raw/train_QA.csv` 的 **245 道标注题**；`test_Q.csv`（317 题，无 gold）不参与划分。
2. **主类型 `primary_type`**（多标签题归为单一主类型）：按优先级 `is_NA > Math > Figure > Reconcile > CrossPaper > Table > Quote` 取第一个值为 1 的题型；全 0 / 缺列归 `Quote`。
3. **分层抽样**：每个 `primary_type` 组内单独抽 dev：
   - `n_dev = max(1, round(类题数 × 0.2))`
   - `pandas` `group.sample(n=min(n_dev, 类题数), random_state=42)`
   - 其余为 `train`
4. **输出**：`data/processed/split.csv`，245 行，列 `id, primary_type, split`；`train 195 / dev 50`，dev 与 train 交集为空、并集 = 245。**一经冻结不得更改**（改划分 = 此前所有 dev/all 结果作废）。
5. **实际分布**（以 `split.csv` 实测为准）：

| primary_type | dev | train | 合计 |
|---|---:|---:|---:|
| Quote | 33 | 130 | 163 |
| Table | 6 | 23 | 29 |
| Figure | 3 | 13 | 16 |
| Math | 5 | 20 | 25 |
| is_NA | 1 | 4 | 5 |
| CrossPaper | 1 | 2 | 3 |
| Reconcile | 1 | 3 | 4 |
| **合计** | **50** | **195** | **245** |

6. **dev 50 的题目 ID**（固定，勿手改）：
   `q001,q009,q037,q046,q055,q056,q057,q061,q073,q082,q103,q113,q119,q122,q134,q150,q160,q183,q191,q196,q203,q209,q215,q216,q222,q227,q266,q274,q286,q288,q296,q336,q342,q365,q392,q423,q439,q444,q446,q451,q452,q464,q496,q498,q515,q528,q538,q546,q559,q570`
   - `q061` 是 is_NA（无 gold 引用）：所以**检索层评价用 dev49**（`run_retrieval_eval.py` 自动跳过无 gold 引用的题）；**端到端评价用 dev50**（含这 1 道拒答题）。
7. **复现命令**（在仓库根目录，需 `data/raw/train_QA.csv`）：

```bash
python -c "from pathlib import Path; from src.eval.split import make_split; make_split(Path('data/raw/train_QA.csv'), Path('data/processed/split.csv'))"
# 等价：python -m src.eval.split
# 校验：sha256 前 16 位应为 c4a95c957b47fb1b（2026-12-29 实测重建字节完全一致）
```

8. **脚本里怎么用**：
   - `scripts/run_eval.py --split dev | train | all`：读取 `data/processed/split.csv` 过滤（`all` = train+dev = 245）；`--split test` 读 `test_Q.csv` 的 317 题（无打分）。
   - `scripts/run_retrieval_eval.py --split dev`：读同一 `split.csv`，跳过无 gold 引用的题（dev49）。
   - `scripts/submit.py`：固定产出 `test_Q.csv` 317 题的提交文件。
9. **口径提醒**：dev 50 曾参与 10 月配置选择/调试，**不是独立泛化测试集**；新实验须在 dev 上比较，正式结论看 245 全量（`--split all`）或独立留出集；dev50 分数与 all-245 分数不可混比。

## 3. Chunking 配置

| 配置 | 值 | 使用范围 |
|---|---|---|
| **正式（当前）** | **500 词窗口 / 50 词 overlap**（步长 450） | 全部 configs（`corpus.chunk_size_tokens: 500`, `chunk_overlap_tokens: 50`）；`chunks.jsonl` 由 `scripts/build_index.py` 按 config 生成【实测：median 500】 |
| 代码默认 | **400 / 40**（`src/ingest/chunk.py:17-18` `DEFAULT_CHUNK_WORDS/OVERLAP_WORDS`） | **仅作函数未传参时的默认值**（单测/直接调用），**没有任何 config 或历史实验使用 400/40** |
| 历史 118 篇语料 | 2708 chunks，同为 500/50（PR#3 `docs/RAG-LAB.md` 声明） | 旧语料未入库，**不可复现** |

## 4. 检索基线（M1–M4）

检索层指标：**dev49**、文档级（chunk 先按 ref_id 去重，K 为文档数，分母为 gold 文档数）、top_k=50。

| ID | 方法 | 实现与参数（代码实际值） | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|---|
| M1 | TF-IDF + cosine | `src/sparse/tfidf.py`：`TfidfVectorizer(lowercase, token_pattern [a-z0-9]+, sublinear_tf=True)` + L2 + 余弦 | .694 | .898 | .918 | .8039 |
| M2 | BM25 | `src/sparse/bm25.py`：rank_bm25 `BM25Okapi`（k1=1.5, b=0.75），token `[a-z0-9]+`；PR#3 `InvertedBM25` 同公式倒排（实测 60 题 top-50 与 rank-bm25 **0 差异**，30 题 1.46s→0.01s） | .694 | .888 | .918 | .8002 |
| M3 | Dense（BGE-small） | `src/dense/dense.py`：`BAAI/bge-small-en-v1.5`，query 前缀 `Represent this sentence for searching relevant passages: `，L2 点积；向量缓存 `data/cache/emb_BAAI_bge-small-en-v1.5_2868.npy` | .408 | .755 | .827 | .5764 |
| M4 | Hybrid（加权 RRF） | `src/dense/hybrid.py`：`Σ w/(k+rank)`，k=60；**w_sparse 0.7 / w_dense 0.3**（标准 0.5/0.5 也在日志） | .612 | .908 | .939 | .7589（0.5/0.5: .582/.878/.949/.730） |

来源：`experiments/retrieval_log.csv`（已入库 public，11 行，含融合权重扫描 w=1.0/0.8/0.7/0.6/0.5）。

## 5. 查询增强（M6 / M7）

实现：`src/augment/query_augment.py`

| 项 | 值 |
|---|---|
| 策略 | `paraphrase`（开题里的 Rewrite/等义改写）、`expansion`、`abstraction`；prompt sha256-16：`b0eec67557af0bd6` / `4c06dc2ddf2f9617` / `a290f9e313739cc7` |
| 变体生成 | 恒含 original；每策略 1 条变体（LLM temperature=0，缓存），上限 1+3 条（`_VARIANT_CAP=3`） |
| 变体融合 | `fuse_variant_hits`：跨变体 RRF（k=60，等权） |
| M7 规则路由 | `adaptive_strategy`：判断题→original；数字/单位题→expansion；长题(>24 词)→abstraction；定义题→paraphrase；否则 original。245 题分布：expansion 136 / original 83 / abstraction 20 / paraphrase 6【实测】 |
| 现行 config 用法 | `aug_expansion_v3`、`aug_expansion`、`abl_*`、`deepseek_optimized/original`：`strategies: [expansion]`；`aug_expansion_dedup`：expansion |

## 6. 问答链路（M5 / PR#3 组件）

统一装配：`src/rag/pipeline.py: QAPipeline`（`run_eval.py`、`submit.py`、`diagnose.py` 共用；Issue #2 后唯一入口）。

```
query → [augment + RRF] → retrieve(top_k=50) → rerank → select_evidence → reader（+ retry） → Answer
```

| 组件 | 实现（文件） | 关键参数 / 默认值 |
|---|---|---|
| Retriever | `pipeline.build_retriever` | tfidf / bm25 / **bm25_indexed**（PR#3 倒排）/ dense / hybrid |
| Rerank | `src/rag/rerank.py` | `cross_encoder`：`cross-encoder/ms-marco-MiniLM-L-6-v2`，截断 4000 字符，batch 32，`top_k_after` 16 / 24；`lexical`（PR#3 `LexicalReranker`）：48 词窗口、24 步长、IDF 覆盖、`context_words` 0/64 |
| Evidence Window | `src/rag/evidence.py` | 策略：`top_chunks` / **`top_chunks_dedup`** / `doc_diverse` / `doc_grouped` / `ranked_passages`；`n_evidence` 默认 8（grounded 10 / fast 12 / grounded_cross_small 4）；`keep_neighbor_chunks=true`、`neighbor_words=0`（=整块邻接）；`max_total_words` 支持但无 config 使用 |
| Reader `json` | `src/rag/generate.py` | `SYSTEM_PROMPT`(7 键 JSON)：`197f4dea9a6ad840`，4089 字符 |
| Reader `review` | `generate.py`（REVIEW_PROMPT `73beb51ee0d751d9`, 5046） | `review_sources=True`：无合法 refs 判 is_blank |
| Reader `grounded` | `src/rag/grounded.py`（PROMPT `e12392da3ec2fa25`, 651） | 编号引用 [1..n] + `response_format json_schema strict`；可配 `extract_direct`（`src/rag/extractive.py` 规则直抽）；`recover_*` 补救 |
| Reader `local` | `src/rag/local_reader.py` | 纯规则、无 LLM（合成基准/演示用） |
| Retry | `pipeline.read_with_retry` | 仅 grounded/review 可用；`retry_chunks=5`（review）：保留 3 主块 + 原 BM25 的 5 篇新 doc，`top_chunks_dedup` 重读；`retry_chunks=6`（grounded_retry）：2 主块+原 BM25 补齐 |
| 兜底 | `pipeline.fallback_answer` | 异常→is_blank，**保留题面 unit** |
| 提交 schema | `scripts/submit.py: validate` | 列顺序 + explanation 非空 + is_blank 行证据列全空 + 引用在 metadata + 禁用 `<>~` |

**PR#3 新增（已实现，端到端收益未经独立复核）**：InvertedBM25、LexicalReranker、top_chunks_dedup、grounded/local/extractive reader、retry、demo/ask/compare_evidence/benchmark_bm25/check_llm 脚本、benchmarks/synthetic25（虚构语料 25 题）。

## 7. 评分体系

| 项 | 值 |
|---|---|
| 官方 Scorer | `Score.py`（竞赛数据页随包发布），sha256-16 **`e5050458932b7a3f`**，33536 B（`data/raw/Score.py` == 仓库根 `Score.py`，不入 git） |
| 公式 | `WattBot Score = 0.75×answer_value + 0.20×Citation_F1 + 0.05×is_NA` |
| 数值 | ±0.1% 相对容差；派生题容差带 `[low,high]`（提交单值）；陈述区间 `(low,high)`（两端点）；禁用 `< > ~` |
| 布尔 | gold `0/1`（50 题）；prompt v3 起输出 1/0（此前 TRUE/FALSE 丢 47/50，已修） |
| 拒答 | value/ref_id/ref_url/supporting_materials 全 `is_blank`；**answer_unit 保留题面给定** |
| 宽容度（实测） | `()`/`[]` 区间都接受、容差带内单值计对、`Scope 2`→`2` 归一 |
| bootstrap CI | `scripts/bootstrap_ci.py` 已修（真有放回 + 重复后缀对齐）；旧 CI 作废 |

## 8. 历史实验代码线（本机私有 `main`，未推送）

| commit | 时间 | 内容 |
|---|---|---|
| `fb60d8b` | 10-25 23:46 | 122 篇语料 + 首批 dev 检索基线（2868 chunks 重建） |
| `418f167` | 10-26 01:12 | QA 闭环（doc_diverse 证据 + DeepSeek） |
| `83256cf` | 10-26 09:41 | prompt v2（输出契约 + few-shot） |
| `77d8900` | 10-26 12:40 | Dense + RRF Hybrid + 权重扫描 |
| `240b11d` | 10-26 17:11 | M5 重排 + M6 三策略 |
| `f13add8` | 10-26 22:38 | 消融配置 ×5 + bootstrap CI + M7 自适应路由 |
| `6429800` | 10-27 05:16 | 六配置 all-245 消融 + **TF 0/1 修复**（v3 prompt） |
| `7ff4efd` | 10-27 12:26 | NA unit 修复 + WRITEUP + 冻结 v1.0-submission |
| `14f5b03` | 10-27 16:14 | 改 SYSTEM_PROMPT 一行标题（→缓存失效，10-28 重跑 30 题漂移） |
| `e82a740` | 10-28 13:11 | 统一 pipeline + bootstrap 修复 |
| `1587501`/`09761e0` | 11-10 / 12-21 | PR#1 / PR#3（贡献者，基于公开快照 `2831d46`） |
| `8c23422`/`c54a235` | 12-29 | 合并 PR#3 + 回归测试；docs 口径修正 |

## 9. 模型

| 用途 | 模型 |
|---|---|
| 生成 + 查询增强 | DeepSeek API `deepseek-flash`（`LLM_KIND=openai`，`https://api.deepseek.com`，temperature=0） |
| Dense | `BAAI/bge-small-en-v1.5` |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| 历史本地（RAG-LAB 记载） | Qwen2.5-7B-Instruct GGUF（llama-server） |

## 10. 基线配置（唯一）

- **`configs/research_baseline.yaml`**（本次新建；2026-12-29 升版）= `configs/deepseek_optimized.yaml` 参数（仅 run_name 与 `generation.thinking` 不同）：`bm25_indexed` + top_k 50；`top_chunks_dedup` evidence_k 8 + 整块邻接；Cross-Encoder top_k_after 24；expansion；`reader: review` + `retry_chunks: 5`；temperature 0；**`thinking: false`（请求体 `thinking={"type":"disabled"}`，不思考）**；cache_dir `cache/llm-deepseek`。
- **思考模式事实（2026-12-29 实测）**：`deepseek-flash` 在请求体不传 `thinking` 字段时服务端**默认开启思考**（历史 `cache/llm` 4366 条与 `cache/llm-deepseek` 均带 `reasoning_tokens`）；关闭需显式 `thinking: {"type": "disabled"}`（`reasoning_effort: "none"` 同样有效；`enable_thinking: false` **无效**）。客户端仅在 `generation.thinking: false` 时发送该字段；关闭模式的缓存键额外含 `"th": "disabled"`，与思考模式缓存互不命中。
- 历史提交基线：`configs/aug_expansion_v3.yaml`（`bm25`、`top_chunks` 8、`cross_encoder` 16、expansion、json reader）。

## 11. 结果位置（本地，不入库）

- 端到端：`experiments/<run_name>_<split>_<MMDD_HHMM>/`：`predictions.csv`、`solution.csv`、`score_output.txt`
- 检索：`experiments/retrieval_log.csv`（入库）
- 提交：`experiments/submissions/*.csv`；Kaggle refs 见 `docs/WRITEUP`/记录：0.867/0.862（57688803）、60658838（late 探测同分）
- 关键端到端数：**M6 修复后 245-all = .869/.836/.996/OVERALL .869**（`aug-expansion-v3_all_1028_1435`）；**M5 修复后 = .857/.849/.996/.862**（`bm25-rerank-topn_all_1028_1509`）

## 12. 复现命令

```bash
python scripts/build_index.py --config configs/research_baseline.yaml
python scripts/run_eval.py --config configs/research_baseline.yaml --split all
python scripts/submit.py --config configs/research_baseline.yaml --out experiments/submissions/<name>.csv
python Score.py data/raw/train_QA.csv experiments/<run>/predictions.csv
pytest -q    # 99 passed（含入口一致性 2 条）
```

## 13. 已知限制（基线不得掩盖）

1. **口径断裂**：2026-10-27 消融（A 批）为 TF 修复前 prompt v2；修复后仅 M5/M6 重测（B 批）。A 批与 B 批不可相减；`docs/EXPERIMENTS.md` 已标注 †。
2. **LLM 非确定性**：temperature=0 下改 prompt 一行 → 30/245 题答案变（0.865↔0.869，净 +1 题）；比较须带 CI。
3. **历史 run 未记录 Git SHA / prompt hash**（仅时间戳可映射到 commit）；建议新实验在 run 目录写 `meta.json`（SHA/config/prompt hash）。
4. **PR#3 的 50-dev 数字（0.8187 vs 0.8577）仅文档声明**，预测未入库；`grounded/7B` 行为 PR#3 历史文档（旧语料），不可复现。
5. **开题缺口**（见 `docs/OPENING_GAP.md`）：A6 chunk 敏感性、ThinkQE、Decomposition/多跳、多模态/OCR、速度-准确率分析未做。
