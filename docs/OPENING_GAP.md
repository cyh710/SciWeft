# 开题目标完成情况（OPENING_GAP）

冻结日期：2026-12-29 · 基线：`docs/BASELINE.md`（`c54a235`）

状态图例：**已实现**（代码在库）/ **已运行**（有本地运行产物）/ **已验证**（本地复算或测试通过）/ **已整合**（纳入统一 pipeline 并进入基线配置）/ **未实现**（无代码或无结果）/ **已声明未复核**（仅文档）。

## 1. 任务与方法矩阵（开题主承诺）

| 开题承诺 | 状态 | 证据 | 缺口/备注 |
|---|---|---|---|
| 比赛选择（WattBot 2026） | **已整合** | 数据 122/245/317；提交记录 | — |
| M1 TF-IDF + cosine（课内方法） | **已实现·已运行·已验证** | `src/sparse/tfidf.py`；retrieval_log dev49 .694/.898/.918/.804 | — |
| M2 BM25（强稀疏基线） | **已实现·已运行·已验证** | `src/sparse/bm25.py` + PR#3 `InvertedBM25`（60 题 0 差异） | — |
| M3 Dense（BGE-small） | **已实现·已运行** | `src/dense/dense.py`；dev49 .408/.755/.827/.576 | — |
| M4 Hybrid（RRF） | **已实现·已运行** | `src/dense/hybrid.py`；加权 0.7/0.3 dev49 .612/.908/.939/.759 | 端到端未胜 BM25（0.646/0.673 dev50） |
| M5 Cross-Encoder 重排 | **已实现·已运行·已验证** | `src/rag/rerank.py`；dev50 .745；B 批 all245 .862 | — |
| M6 Query Augmentation（三策略） | **已实现·已运行·已整合** | `src/augment/query_augment.py`；dev50 paraphrase .746 / expansion .755 / abstraction .749；B 批 M6 .869 | **策略级简化重实现**（非 UniRAG 联合训练复现，已按计划声明） |
| M7 Adaptive 路由 | **已实现·已运行** | `adaptive_strategy`；all245（A 批）0.727 < 0.735 固定 expansion | **负结果**：未优于固定策略（开题预期“预计更稳”，未兑现——按计划如实记录） |
| 统一评价（Recall/MRR/Citation F1/Score） | **已实现·已验证** | `src/eval/retrieval_metrics.py`；官方 `Score.py`（sha `e5050458932b7a3f`） | — |

## 2. 消融实验（开题 A1–A5 必做，A6 可选）

| 消融 | 状态 | 结果 | 备注 |
|---|---|---|---|
| A1 w/o Query Augmentation | **已运行（A 批）**；B 批仅差 M6/M5 | A 批 .712 vs M6 .735；B 批 M5 .862 vs M6 .869 | B 批已重测；A 批其余口径见 EXPERIMENT_STATUS |
| A2 w/o Dense（BM25 vs Hybrid） | **已运行（A 批）** | hybrid .733 vs bm25 .735（B 批基线） | 结论：Dense 增益可由重排替代 |
| A3 w/o Sparse（Dense-only） | **已运行（A 批）** | abl_dense .680（全场最低） | 结论：Sparse 最大贡献 |
| A4 w/o Reranker | **已运行（A 批）** | .719 vs .735 | 未完成统一 B 批重跑 |
| A5 Fixed vs Adaptive | **已运行（A 批）** | 0.727 vs 0.735（固定胜） | 负结果 |
| A6 Chunk 敏感性（可选） | **未实现** | — | 只有 500/50 一档；400/40 仅代码默认未跑过 |

## 3. 评估与误差分析

| 项 | 状态 | 说明 |
|---|---|---|
| 检索层 R@1/5/10、MRR | **已运行·已验证** | dev49（chunks=2868）全表见 retrieval_log.csv |
| 官方端到端分数（245 all、50 dev） | **已运行** | B 批：M6 .869 / M5 .862；dev50 各配置见 EXPERIMENT_STATUS |
| 分题型误差（Quote/Table/Figure/Math/CrossPaper/Reconcile/is_NA） | **已运行（旧）** | Score.py breakdown：Quote 12.4% / Table 5.3% / Figure 17.6% / Math 36.0% / is_NA 20.0% / CrossPaper 31.6% / Reconcile 27.3%（10-27 v3 版本）；**需在 B 批重算** |
| 错误分类（组件口径 63 / Score.py wrong 33） | **已运行（旧）** | 互斥分解 30/21/11/1；B 批未重做 |
| 真实错误案例集（≥6 个） | **已实现（工具）** | `scripts/export_cases.py`；`diagnose.py` 归因；B 批未重导出 |
| Bootstrap 置信区间 | **已实现·已修** | `scripts/bootstrap_ci.py` 真有放回；B 批未重算 |

## 4. 竞赛提交

| 项 | 状态 | 值 |
|---|---|---|
| 有效 Kaggle 提交 | **已完成** | 0.722 → 0.729 → 0.751 → **0.867 / 私有 0.862**（57688803；5 次公开提交） |
| 最终提交冻结（config+commit） | **已整合** | `aug_expansion_v3.yaml`；提交 csv「w5_naunit.csv」本地；对应 `docs/WRITEUP` 披露 |
| late 提交通道 | **已验证可提交** | 2026-12-29 探测 ref 60658838 = .867/.862（同分） |
| PR#3 新基线提交（deepseek_optimized） | **运行中** | w6 全量 test 317 题（2026-12-29 启动，见子代理） |

## 5. 近期顶会方法对照（开题承诺）

| 论文 | 状态 | 说明 |
|---|---|---|
| UniRAG（ACL 2025）三策略 | **已实现（策略级简化）** | paraphrase/expansion/abstraction；已在 `docs` 标注“论文启发简化重实现、非完整联合训练复现” |
| ThinkQE（EMNLP 2025） | **未实现** | 计划中的条件项：未做公开代码可行性门 |
| ReAL / ChainRAG / RQR | **未实现** | 仅相关工作的引用；开题定位本为 Related Work |
| ChainRAG 式 Decomposition / progressive retrieval | **未实现** | 开题 M7 自适应里的扩展方向；无代码 |
| 复现边界声明 | **已完成** | README/WRITEUP 明确“简化重实现”与差异 |

## 6. 加分扩展（开题 §12.3）

| 加分项 | 状态 | 说明 |
|---|---|---|
| Adaptive 优于固定策略 | **已运行；未达成** | 0.727 < 0.735（负结果） |
| CrossPaper/Reconcile 多跳分解 | **未实现** | — |
| 表格/图形专门解析器或多模态 | **未实现** | 纯文本管线；图/表仅靠文本抽取（Table/Figure 错误率尚可） |
| 小模型 Query Reasoner | **未实现** | — |
| 速度-准确率分析 | **部分** | PR#3 有 `benchmark_bm25.py`（倒排 BM25 提速 100x 实测）与 `--benchmark` 计时；无系统“准确率-延迟”曲线 |
| Grounded Reader / 编号引用 / 证据去重 / retry | **已实现·已整合（PR#3）** | 开题未列（超纲）；50-dev 0.8577 仅文档声明，未复核 |

## 7. 明确未完成 / 缺口清单

1. **A6 Chunk 敏感性**（仅 500/50 一档）未做。
2. **B 批（统一管线 + TF 修复后）消融未补全**：abl_no_rerank、abl_dense、abl_hybrid、aug_adaptive 仍是 A 批（prompt v2）结果。
3. **题型误差/案例/CI 的 B 批重算**未做（现引用均为 10-27 v3 版）。
4. **ThinkQE / Decomposition / 多模态表格图 / 小模型 Query Reasoner / 速度-准确率曲线** 未实现。
5. **PR#3 50-dev 数字（0.8187→0.8577）未独立复核**（无预测入库）；`deepseek_optimized` 尚未有 all-245 成绩（w6 test 正在跑）。
6. **实验可追溯性**：历史 run 目录无 Git SHA / prompt hash / config 副本（需新约定）。
