# 历史实验及可信度（EXPERIMENT_STATUS）

冻结日期：2026-12-29 · 对应基线：`docs/BASELINE.md`（`c54a235`）

> 判定口径：
> - **已运行** = 有本地产物（predictions/score_output）且当前数据/代码可追溯到它；
> - **可信** = 分项自洽（`0.75×value+0.20×refF1+0.05×NA≈OVERALL`）、配置已知、数据集已知；
> - **可复现** = 用当前代码 + 现成缓存无需再调 API 即可复算（或确定性）；
> - **未复核/不可复现** = 仅文档声明、缺产物或依赖（模型/旧语料）缺失。

## 0. 总结表（按可信度）

| 结果 | 值 | 批次/口径 | 可信度 | 可复现 |
|---|---|---|---|---|
| 检索层 TF-IDF/BM25/Dense/Hybrid/RRF sweep（dev49） | 见 §1 | 10-25/10-26，dev49，chunks=2868 | **可信**（本地重算 TF-IDF/BM25 一致；Dense/Hybrid 代码+缓存可复算） | 是（纯 CPU，无需 LLM） |
| dev50 QA 基线链（W1→W3：0.714 → 0.745 → 0.746/0.755/0.749） | 见 §2 | dev50，prompt v1/v2，`doc_diverse`/`top_chunks` | 可信（已运行、分项自洽） | 否（LLM 缓存已因 prompt 变更失效） |
| **M5 修复后 all-245：bm25_rerank_topn** | **.857/.849/.996/0.862** | B 批 10-28 统一管线 | **可信**（自洽） | 否（需 API） |
| **M6 修复后 all-245：aug_expansion_v3** | **.869/.836/.996/0.869** | B 批 10-28 统一管线 | **可信**（自洽） | 否（需 API） |
| M6 首次 TF 修复版 all-245 | .865/.829/.996/0.865 | 10-27 04:41（旧 run_eval，prompt v3） | 可信但**与 10-28 版不互比**（prompt 一行差异→30 题漂移） | 否 |
| 六配置消融（10-27，含 M6 0.735、M7 0.727、w/o CE 0.719、w/o BM25 0.680、Hybrid 0.733、w/o Exp 0.712） | 见 §3 | **A 批：prompt v2，TF 修复前** | 旧口径，**不可与 B 批相减**；内部彼此可比 | 否 |
| PR#3 DeepSeek 50-dev：original 0.8187 / optimized 0.8577 | §4 | 50-dev，contributor | **仅文档声明**（无预测入库） | 否 |
| PR#3 RAG-LAB（118 文/Qwen 7B 等）历史 | 0.3553 等 | 118 篇旧语料 | 档案，**不可复现**（旧语料缺） | 否 |
| Kaggle 提交 | .722/.689 → … → **.867/.862** | 竞赛 test 317，public/private | **可信**（Kaggle 官方记录） | — |
| w6（PR#3 deepseek_optimized 全 test） | 运行中 | 2026-12-29 | 待完成 | — |

---

## 1. 检索层（dev49，chunks=2868，纯 CPU，全部可复现）

`experiments/retrieval_log.csv`（已入库）：

| timestamp | method | R@1 | R@5 | R@10 | MRR | 备注 |
|---|---|---|---|---|---|---|
| 10-25 22:29 | bm25 | .6939 | .8878 | .9184 | .7968 | chunks=2797（修语料前，旧） |
| 10-25 22:29 | tfidf | .6939 | .8980 | .9184 | .8004 | chunks=2797（旧） |
| 10-25 23:46 | bm25 | .6939 | .8878 | .9184 | **.8002** | chunks=2868 ✅ |
| 10-25 23:46 | tfidf | .6939 | .8980 | .9184 | **.8039** | chunks=2868 ✅ |
| 10-26 12:13 | dense (bge-small) | .4082 | .7551 | .8265 | .5764 | 2868 ✅ |
| 10-26 12:13 | hybrid 0.5/0.5 (rrf k=60) | .5816 | .8776 | .9490 | .7299 | 2868 ✅ |
| 10-26 12:39 | hybrid_w1.0（=bm25） | .6939 | .8878 | .9184 | .8002 | 扫描 |
| 10-26 12:39 | hybrid_w0.8 | .6633 | .8980 | .9082 | .7822 | 扫描 |
| 10-26 12:39 | **hybrid_w0.7** | .6122 | .9082 | .9388 | .7589 | 扫描最优（选入 config） |
| 10-26 12:39 | hybrid_w0.6 | .6224 | .8776 | .9388 | .7569 | 扫描 |
| 10-26 12:39 | hybrid_w0.5 | .5816 | .8776 | .9490 | .7299 | 同 12:13 |

- **状态**：已运行 ✅ / 已复核（两次 bm25、tfidf 数字重算一致；InvertedBM25 与 rank-bm25 60 题 0 差异）✅
- **数据**：dev49（有 gold 的 dev 题），文档级 Recall/MRR，chunk 先按 ref_id 去重。
- **说明**：chunks=2797 的两行是语料修复前（120 篇），仅留档，不应引用。

## 2. 端到端 dev50（QA 链路演进，10-26）

| run 目录 | 配置/特征 | prompt | n | value | ref F1 | OVERALL | 备注 |
|---|---|---|---|---|---|---|---|
| `baseline-bm25_dev_1026_0013` | doc_diverse + 5 题 smoke | v1 | 5 | .800 | .800 | .810 | **n=5，不可比** |
| `baseline-bm25_dev_1026_0018` | doc_diverse 证据 | v1 | 50 | .520 | .550 | .549 | 初版 |
| `baseline-bm25_dev_1026_0038` | — | v1 | 50 | .020 | .020 | **.069** | **作废**：API 429 限流全题失败 |
| `baseline-bm25_dev_1026_0059` | — | v1 | 50 | .000 | .000 | **.050** | **作废**：模型名错（400） |
| `baseline-bm25_dev_1026_0106` | doc_diverse | v1 | 50 | .680 | .803 | **.721** | 首个有效端到端 |
| `baseline-bm25_dev_1026_0838` | doc_diverse | v2 | 5 | 1.000 | .600 | .920 | **n=5，不可比** |
| `baseline-bm25_dev_1026_0839` | doc_diverse | v2 | 50 | .680 | .777 | **.714** | |
| `hybrid-rrf_dev_1026_1214` | hybrid 0.5/0.5 | v2 | 50 | .600 | .733 | .646 | RRF 端到端降分 |
| `hybrid-rrf_dev_1026_1226` | hybrid 0.7/0.3 | v2 | 50 | .640 | .720 | .673 | 同上 |
| `bm25-rerank_dev_1026_1539` | CE 重排 + doc_diverse | v2 | 50 | .620 | .717 | .657 | **重排×doc_diverse 互斥** |
| `bm25-rerank-topn_dev_1026_1627` | CE 重排 + top_chunks | v2 | 50 | .720 | .780 | **.745** | 新骨干 |
| `hybrid-rerank_dev_1026_1636` | hybrid7/3+CE+top_chunks | v2 | 50 | .720 | .780 | .745 | 与 bm25 重排打平 |
| `aug-paraphrase_dev_1026_1642` | + paraphrase | v2 | 50 | .720 | .787 | .746 | |
| `aug-expansion_dev_1026_1651` | + expansion | v2 | 50 | .740 | .757 | **.755** | 三策略最优 |
| `aug-abstraction_dev_1026_1702` | + abstraction | v2 | 50 | .720 | .800 | .749 | |

- 可信度：均为此前本地真实运行（自洽：如 .75*.74+.2*.757+.05*1=.75475≈.755 ✓）✅
- 用途限制：dev50 曾用于配置选择 → 不能当独立泛化估计；与 245-all/公榜不可混。

## 3. 端到端 all-245 消融（A 批 10-27 / B 批 10-28）

### A 批（prompt v2，TF 0/1 修复前；本地 main commit ≈`f13add8`→`6429800` 之间；内部互相比）

| 配置 | run 目录 | value | ref F1 | OVERALL | 自洽 |
|---|---|---|---|---|---|
| w/o Cross-Encoder (`abl_no_rerank`) | `abl-no-rerank_all_1027_0229` | .661 | .865 | .719 | ✓ |
| w/o BM25 → Dense (`abl_dense`) | `abl-dense_all_1027_0300` | .624 | .807 | .680 | ✓ |
| Hybrid 替代 BM25 (`abl_hybrid`) | `abl-hybrid_all_1027_0333` | .686 | .845 | .733 | ✓ |
| M5（w/o Expansion, `bm25_rerank_topn`） | `bm25-rerank-topn_all_1027_0412` | .661 | .833 | .712 | ✓ |
| M6（expansion, `aug_expansion`） | `aug-expansion_all_1027_0427` | .690 | .841 | .735 | ✓ |
| M7（`aug_adaptive`） | `aug-adaptive_all_1027_0356` | .678 | .847 | .727 | ✓ |

> 注意：10-27 04:41 的 `aug-expansion-v3_all_1027_0441`（.865/.829/0.865）是**TF 修复后**的 v3，不属于 A 批。

### B 批（2026-10-28，统一 pipeline `e82a740`，prompt v3）

| 配置 | run 目录 | value | ref F1 | NA | OVERALL | 自洽 |
|---|---|---|---|---|---|---|
| M6 `aug_expansion_v3` | `aug-expansion-v3_all_1028_1435` | .869 | .836 | .996 | **.869** | ✓ |
| M5 `bm25_rerank_topn` | `bm25-rerank-topn_all_1028_1509` | .857 | .849 | .996 | **.862** | ✓ |

**未完成**：`abl-no-rerank_all_1028_1536`、`abl-no-rerank_all_1229_1712` 无 score（中断）；剩余 3 个 A 批消融未在 B 批重跑。

**漂移事实**：`14f5b03` 改 SYSTEM_PROMPT 一行标题 → 缓存全失效 → 245 题重答，30 题答案变，0.865→0.869。

## 4. PR#3 文档声明（无本地产物，未复核）

| 实验 | 数 | 来源 | 说明 |
|---|---|---|---|
| DeepSeek 50-dev original (`deepseek_original`) | value 41/50, refF1 .7733, **0.8187** | README（PR#3） | 与公式自洽（0.75*.82+.2*.7733+.05*.98≈.8187） |
| DeepSeek 50-dev optimized (`deepseek_optimized`) | 43/50, .8133, **0.8577**；差 +.0390，CI [−.0217,+.1080] | README（PR#3） | 自洽；CI 跨 0（作者自陈） |
| RAG-LAB grounded retry (Qwen7B, 50 dev, 118 docs) | 0.3875→0.4285 | RAG-LAB.md | 旧语料，不可复现 |
| RAG-LAB 本地模型矩阵（1.5B/7B） | .1547→.3553 | RAG-LAB.md | 档案 |

## 5. Kaggle 提交（test 317，官方记录）

| ref | 文件 | date | public | private |
|---|---|---|---|---|
| 57638996 | w1_placeholder | 10-25 | .722 | .689 |
| 57649444 | w1_prompt_v2 | 10-26 | .729 | .713 |
| 57669464 | w3_expansion | 10-26 | .751 | .754 |
| 57688372 | w4_tf_fix | 10-27 | .867 | .862 |
| 57688803 | w5_naunit（最终） | 10-27 | **.867** | **.862** |
| 60658838 | w5_naunit（late 探测，同分） | 12-29 | .867 | .862 |

## 6. 不一致 / 不可复现清单

1. **EXPERIMENTS.md 旧表口径**（10-27 前版本）：M6 行 0.690/0.841/0.865 曾不自洽（已由 `c54a235` 改正 B 批 0.869/0.836/.869；A 批行标 †）。
2. **bootstrap CI** 数值来自修复前实现（已弃用；`EXPERIMENTS.md` 已注明）。
3. **`retrieval_log.csv` 前两行**（2797 chunks，旧语料）与 2868 行不可比。
4. **wave 同配置两次运行差异**（0.865 vs 0.869）：LLM 非确定性 + prompt 文本变更 — 不是 bug；不能把单次差当显著。
5. **各样例 run 无 Git SHA、无 prompt hash 记录**（只能靠时间戳映射 commit）——后续需在 run 目录写 meta.json。
6. **`baseline-bm25_dev_1026_0038/0059`** 为限流/配置错误作废结果，勿引用。
7. **PR#3 50-dev 数字** 无预测入库，不可复核；与 245-all/公榜不可比。
8. **RAG-LAB 118 篇语料**未入库，其所有数字不可复现。
