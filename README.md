# SciWeft

科学文档检索增强问答（RAG）管线，为 [WattBot 2026](https://www.kaggle.com/competitions/WattBot2026) 竞赛构建。对给定问题从 122 篇科学文献中检索证据，输出规范化数值答案、文档级引用与逐字证据引用；语料无法回答时按官方约定拒答。

原作者的历史提交公榜为 0.867（submission 57688803）。[原始实验](docs/EXPERIMENTS.md) · [原始提交说明](WRITEUP.md)

## 正式 Research Baseline（团队新实验统一使用）

**唯一正式实验基线：`configs/research_baseline.yaml`**（参数与 `configs/deepseek_optimized.yaml` 逐项一致，仅 `run_name: research-baseline` 与 `generation.thinking: false` 不同，已逐项核对）。后续所有团队成员的新实验都以它为准，且**所有新实验统一关闭 DeepSeek 思考模式（`generation.thinking: false`，请求体 `thinking={"type":"disabled"}`）**；**不要用 `aug_expansion_v3.yaml`、`baseline.yaml` 或其他配置作为默认基线**。

> 2026-12-29 口径变更：DeepSeek 模型已更新多版，此前所有历史结果（0.869 / 0.8577 等）都是**不传 thinking 字段、服务端默认思考**的旧口径，与关闭思考的新基线不可混比；旧 LLM 缓存同样不可复用（缓存键含 `"th": "disabled"` 隔离）。

### 基线参数（以 `configs/research_baseline.yaml` 与当前代码为准）

| 项 | 值 |
|---|---|
| 数据版本 | 快照 2026-10-25：122 篇文献 / 2868 chunks（词数 median 500）/ 245 标注题 / 317 测试题；`split.csv` train 195 / dev 50（seed 42 按题型分层；dev 内 49 题有 gold 引用，1 题 is_NA） |
| Chunk | **500 词窗口 / 50 词 overlap**（步长 450）。`src/ingest/chunk.py` 的默认 400/40 不被任何配置使用 |
| 检索 | `bm25_indexed`（倒排 BM25，token `[a-z0-9]+`，k1=1.5 / b=0.75），`top_k: 50` |
| 查询增强 | `augment.enabled: true`，`strategies: [expansion]`；原查询 + 1 条 expansion 变体，**跨变体 RRF（k=60，等权）** 融合（`fuse_variant_hits`） |
| 重排 | `cross_encoder`：`cross-encoder/ms-marco-MiniLM-L-6-v2`，`top_k_after: 24` |
| 证据窗口 | `evidence_strategy: top_chunks_dedup`（前 8 主块、邻接去重、等词数预算内补入新文档），`evidence_k: 8`，`keep_neighbor_chunks: true`，`neighbor_words: 0`（= 整块邻接）；`max_total_words` 未设 |
| Reader | `reader: review`（REVIEW_PROMPT；无合法引用即判 is_blank） |
| Retry | `retry_chunks: 5`（首轮拒答/无合法引用 → 保留 3 主块 + 按原 BM25 排名补 5 篇新文档，重读一次） |
| 生成参数 | `temperature: 0`，**`thinking: false`（不思考，请求体 `thinking={"type":"disabled"}`）**，`max_retries: 5`，`cache_dir: cache/llm-deepseek`；生成/增强模型 `deepseek-flash`（DeepSeek API） |

> Dense（BGE-small）、加权 RRF Hybrid（sparse 0.7 / dense 0.3）、LexicalReranker、grounded/local reader 等仅在消融/实验配置里出现，**不属于正式基线**。

### 数据集划分（train / dev，已冻结，不要重划）

规则实现见 `src/eval/split.py`，产物为 `data/processed/split.csv`（**数据文件不入库**，按下述命令重建，sha256 前 16 位须为 `c4a95c957b47fb1b`）：

1. 只对 `train_QA.csv` 的 **245 道标注题**划分（`test_Q.csv` 317 题不参与）。
2. 每题按优先级 `is_NA > Math > Figure > Reconcile > CrossPaper > Table > Quote` 取第一个为 1 的题型作为唯一主类型（全 0 归 Quote）。
3. 每个主类型内按 8:2 分层抽 dev：`n_dev = max(1, round(类题数 × 0.2))`，`sample(random_state=42)`；得到 **train 195 / dev 50**（无交集、并集 245）。
4. 实际分布：Quote 33/130、Table 6/23、Figure 3/13、Math 5/20、is_NA 1/4、CrossPaper 1/2、Reconcile 1/3（dev/train）。dev 中 `q061` 是 is_NA，故**检索评价用 dev49（有 gold 引用的 49 题），端到端用 dev50**。
5. 重建命令（在仓库根目录）：

```bash
python -c "from pathlib import Path; from src.eval.split import make_split; make_split(Path('data/raw/train_QA.csv'), Path('data/processed/split.csv'))"
```

6. 脚本用法：`run_eval.py --split dev|train|all` 自动按 `split.csv` 过滤；`--split all` = 245 题全量；`--split test` 读 317 题无打分；`run_retrieval_eval.py --split dev` 自动跳过无 gold 引用的题。**dev 50 曾用于 10 月配置选择，不是独立测试集；新实验只在 dev 上调参，最终看 245 全量。** 完整 dev 50 题 ID 与逐项规则见 `docs/BASELINE.md` §2.1。

### 已有结果与基线的区别（不要混用）

- **M6 的 245 题 Overall 0.869 是历史已有结果**：对应历史配置 `configs/aug_expansion_v3.yaml`（`bm25` + `top_chunks` 8 + `cross_encoder` 16 + expansion + json reader）在 2026-10-28 统一管线下的 245 题全量运行（见 `docs/EXPERIMENTS.md`）。**它不等于 `research_baseline.yaml` 的成绩，切勿对号入座。**
- `configs/research_baseline.yaml`（= `deepseek_optimized` 参数）**尚无 245 题全量的本地实测成绩**；上方“DeepSeek 完整语料评测”的 50-dev 0.8577 是开发集结果（贡献者报告，预测未入库、未独立复核），且为旧思考模式口径。
- 2026-12-29 起用不思考新配置重跑旧基线（`--split all` 245 题 + dev 50 子集），**该结果才是本轮正式参照成绩**，完成后另行记录。
- `configs/aug_expansion_v3.yaml` 是**历史竞赛配置**（最终 Kaggle 提交 57688803 所用），仅用于复现历史记录，**不能作为后续新实验的默认基线**。

### 新实验规则（保证公平可比）

1. 从 `configs/research_baseline.yaml` **复制**一份新配置（如 `configs/<exp_name>.yaml`，改 `run_name`）。
2. **只改动你负责验证的那一个变量**（例如只改 `augment.strategies` 或只改 `rerank.top_k_after`），**其余参数逐项保持基线值**。
3. 不要私下改共享参数（chunk 500/50、`temperature`、`thinking`、`cache_dir`、`top_k`、prompt 文本等）；要改先发 PR 更新本基线。**不要重新打开思考模式**（所有对照必须同为不思考）。
4. 每个实验记录：commit SHA、config、数据快照（2026-10-25）、prompt hash、运行目录与分数（见 `docs/BASELINE.md`）。
5. 对比必须在同一数据划分（245 全量 或 50 dev，二选一不可混）、同一评分器、同一 prompt 下进行；temperature=0 下仍有约 30/245 题漂移（±0.4pp 内差异无统计意义）。

### 基线运行

```bash
# 0) 环境：Python 3.13；pip install -r requirements.txt
# 1) 数据：按下方“复现”获取 6 个官方文件与 122 篇语料 PDF 后建索引：
python scripts/build_index.py --config configs/research_baseline.yaml
# 2) 评估：dev 50 题 / 全量 245 题
python scripts/run_eval.py --config configs/research_baseline.yaml --split dev
python scripts/run_eval.py --config configs/research_baseline.yaml --split all
# 3) test 预测（317 题）与官方评分（dev/all 时 run_eval 自动调用 Score.py）
python scripts/submit.py --config configs/research_baseline.yaml --out experiments/submissions/research_baseline.csv
python Score.py data/raw/train_QA.csv experiments/<run>/predictions.csv
```

- **API 配置**：仓库根 `.env`（照 `.env.example`）：`LLM_API_KEY`、`LLM_BASE_URL=https://api.deepseek.com`、`LLM_MODEL=deepseek-flash`、`LLM_KIND=openai`、`LLM_MIN_INTERVAL=0.5`；或用 `SCIWEFT_ENV_FILE` 指向外部文件（已有环境变量优先）。Kaggle 提交在环境变量设 `KAGGLE_API_TOKEN`。按量计费（245 题全量约 ¥6/轮）。
- **结果输出**：`experiments/<run_name>_<split>_<MMDD_HHMM>/`，含 `predictions.csv`、`solution.csv`、`score_output.txt`（`--benchmark` 另写 `timing.json`）；预测/gold 产物不入库。
- **HF 离线**：torch 系脚本带 `HF_HUB_OFFLINE=1`（本地缓存模型：`cross-encoder/ms-marco-MiniLM-L-6-v2`、`BAAI/bge-small-en-v1.5`）。
- 口径与历史可信度详见 `docs/BASELINE.md`、`docs/EXPERIMENT_STATUS.md`、`docs/OPENING_GAP.md`。

## DeepSeek 完整语料评测

研究入口默认使用 [deepseek_optimized.yaml](configs/deepseek_optimized.yaml)。查询扩展和生成由 `deepseek-flash` 执行，倒排 BM25、RRF、MiniLM Cross-Encoder 和证据组装在本机运行。

在 245 道官方训练题中按种子 42 固定 50 道开发题，使用 122 篇文献、2,868 个块和同一份官方评分器。每组从空响应缓存开始。开发集参与了调试和方案选择，以下为本地 DeepSeek Flash 对照结果。

| 方案 | 答案值正确 | 引用 F1 | 总分 | 50 题管线耗时 |
|---|---:|---:|---:|---:|
| [原路线复现](configs/deepseek_original.yaml) | 41/50 | 0.7733 | 0.8187 | 633.2 秒 |
| [去重、来源审查与补检索](configs/deepseek_optimized.yaml) | 43/50 | 0.8133 | **0.8577** | 984.3 秒 |

逐题按官方评分器重算，优化版 7 题涨分、4 题降分、39 题持平。按题目配对有放回抽样 10,000 次（NumPy 种子 42），平均分差为 +0.0390，百分位法 95% 区间为 [−0.0217, +0.1080]。区间跨过零，尚需在独立题集上验证收益。

优化版保留重排前八个主块，合并重复邻块，在原正文预算内从前 24 个候选补入其他来源。首次拒答或未给出合法引用时，最多保留三个主块并从原查询的 BM25 排名补入至多五篇新文献，重读一次。生成提示要求核对统计对象、年份、分母和原始出处。唯一一道不可回答题从误答变为正确拒答，表格题两组均为 7/7，数学分项从 0.5933 降到 0.5733。该实验同时改变多项设置，不能单独归因于其中一项。DeepSeek V4 Pro 的补充实验因单题耗时过长而停止，没有形成分数，不纳入结论。

将 `DATA` 替换为含 `raw/` 和 `processed/` 的数据根目录。按 [.env.example](.env.example) 配置仓库根目录的本地 `.env`，或用环境变量 `SCIWEFT_ENV_FILE` 指向外部配置文件。已有环境变量优先。API 调用按提供商计费。

```bash
python scripts/check_llm.py
python scripts/run_eval.py --config configs/deepseek_original.yaml --data-root DATA --split dev --scorer DATA/raw/Score.py --benchmark
python scripts/run_eval.py --config configs/deepseek_optimized.yaml --data-root DATA --split dev --scorer DATA/raw/Score.py --benchmark
```

## 本地演示

安装依赖后，在仓库根目录运行下面的命令，打开 [本机演示](http://127.0.0.1:8766/)。附带的 9 篇虚构报告和 25 道合成题支持离线试用。

```bash
python scripts/demo.py
```

添加 `--data-root <数据目录>` 可以在页面切换到研究语料，查看检索结果、引用、主块页码和分阶段耗时。研究问答使用 DeepSeek，勾选“仅检索”会跳过 API 查询扩展和生成。命令行也可以直接提问。

```bash
python scripts/ask.py "What was the Heron winding resistance at the reference temperature?" --unit ohms --data-root benchmarks/synthetic25 --show 1
```

本分支新增倒排 BM25、局部窗口重排和编号证据引用。在早期 118 篇语料上独立计时，245 个查询的批次中位耗时从 11.526 秒降至 0.106 秒，前 50 个命中逐项一致。详见 [RAG 实战与复现](docs/RAG-LAB.md)。

## 原始提交管线

```
问题 ──► Expansion 查询增强（原查询 + 扩展查询）
              │
              ▼
        BM25 Top-50 ──► RRF 融合（k=60）
              │
              ▼
   Cross-Encoder 重排 Top-16（cross-encoder/ms-marco-MiniLM-L-6-v2）
              │
              ▼
   证据窗口：Top-8 块 + 相邻块全文（携带 ref_id + 页码）
              │
              ▼
   LLM 生成（deepseek-flash，temperature=0，磁盘缓存，JSON 输出契约）
              │
              ▼
   answer_value · 引用 · 逐字证据 · explanation ──► 官方 Score.py
```

- **分块**：PyMuPDF 逐页文本，提交配置使用 500 词窗口和 50 词重叠，每块携带 `ref_id` 与页码
- **检索**：BM25（rank-bm25）；Dense（BGE-small）与加权 RRF Hybrid 作为消融对照实现
- **查询增强**：Expansion（补充同义/术语表达，保持实体不变），原查询与扩展查询分别检索后 RRF 融合；Paraphrase / Abstraction / 规则路由作为消融对照实现
- **输出契约**：布尔答 `1/0`、区间交 `(low,high)`、单位对齐题面给定值、引用仅限证据窗口内文档、拒答行清空 value/refs/evidence 且保留题面给定 `answer_unit`

## 原作者实验记录（245 训练题全量，官方 Score.py 评分）

| 配置 | value | ref F1 | OVERALL | 口径 |
|---|---|---|---|---|
| BM25 + Cross-Encoder + Expansion（M6） | 0.869 | 0.836 | 0.869 | 修复后（2026-10-28 重测） |
| w/o Expansion（M5） | 0.857 | 0.849 | 0.862 | 修复后（2026-10-28 重测） |
| w/o Cross-Encoder | 0.661 | 0.865 | 0.719 | 修复前 † |
| w/o BM25（全 Dense） | 0.624 | 0.807 | 0.680 | 修复前 † |
| Hybrid(RRF 0.7/0.3) + Cross-Encoder + Expansion | 0.686 | 0.845 | 0.733 | 修复前 † |
| Expansion 换规则路由 | 0.678 | 0.847 | 0.727 | 修复前 † |

注：† 为 TF 0/1 编码修复前的 prompt v2 结果，不可与修复后行相减，待统一管线下重跑；完整口径说明见 `docs/EXPERIMENTS.md`。最终提交公榜 0.867（私有榜 0.862，submission 57688803）；检索层指标（R@1/5/10、MRR）见 `experiments/retrieval_log.csv`。

赛后证据窗口去重实验与对照命令见 [WattBot 2026 证据窗口实验](docs/WATTBOT-EVIDENCE.md)。

## 复现（历史竞赛版本）

> 新实验请用上一节“正式 Research Baseline”的 `configs/research_baseline.yaml`。下面命令复现的是历史提交配置 `aug_expansion_v3.yaml` 与 0.865 的历史分数。

```bash
# 0) Python 3.13；pip install -r requirements.txt
# 1) 比赛数据（本仓库不含，官方规则 §7 禁止再分发；需在比赛页接受规则）：
# 按 .env.example 配置 DeepSeek，在环境变量中设置 KAGGLE_API_TOKEN
pip install kaggle
python scripts/download_competition_data.py   # 6 个官方文件（含官方 Score.py）→ data/raw/
python scripts/download_corpus.py             # 122 篇语料 PDF，限速 5s/篇 + 断点续传
# 2) 索引与实验
python scripts/build_index.py --config configs/baseline.yaml
python scripts/run_eval.py --config configs/aug_expansion_v3.yaml --split all   # → 0.865
# 3) test 预测与官方评分
python scripts/submit.py --config configs/aug_expansion_v3.yaml --out experiments/submissions/final.csv
python Score.py data/raw/train_QA.csv experiments/<run>/predictions.csv
pytest -q
```

torch 系脚本带 `HF_HUB_OFFLINE=1`（模型已在本地缓存时避免联网检查挂起）。

## 仓库结构

```
src/ingest/    PDF 解析、固定分块、证据溯源
src/sparse/    TF-IDF / BM25 检索器
src/dense/     BGE 向量检索 + 加权 RRF Hybrid
src/augment/   三策略查询增强 + 规则路由
src/rag/       证据窗口组装、Cross-Encoder 重排、LLM 客户端（双协议+缓存）、JSON 答案解析
src/eval/      train/dev 分层划分、文档级 R@K/MRR（chunk 先按 ref_id 去重）
scripts/       数据下载、build_index、run_eval、submit、diagnose、bootstrap_ci、sweep_fusion、export_cases
configs/       17 个实验配置，覆盖方法矩阵全部开关
experiments/   retrieval_log.csv（检索实验指标）；预测/gold 产物不入库，从 config 重生成
docs/          EXPERIMENTS.md：实验记录、消融数据与结论
WRITEUP.md     竞赛披露文档
```

## 声明

- 比赛数据（题目、gold、`Score.py`、语料 PDF）归主办方，官方规则 §7 禁止再分发——本仓库不含任何比赛数据，按上方步骤从官方页面获取。
- 生成/嵌入/重排模型在 [`WRITEUP.md`](WRITEUP.md) 提交卡中披露；提交由代码流水线产出。
