# WattBot 2026 证据窗口实验

WattBot 2026 要求从 AI 环境足迹文献中给出规范化答案、支撑文档和原文证据。语料索引覆盖 122 篇文献，官方提供 245 道有标注题和 317 道测试题。WattBot Score 中答案值占 75%，文档引用 F1 占 20%，拒答占 5%。测试题附有目标单位。算术题可能使用容差区间，原文范围题则要求给出两个端点。比赛于北京时间 2026 年 12 月 3 日截止，私榜于 12 月 7 日开放。本页记录赛后的复现实验。 [赛题](https://www.kaggle.com/competitions/WattBot2026) · [数据](https://www.kaggle.com/competitions/WattBot2026/data) · [评分](https://www.kaggle.com/competitions/WattBot2026/overview/evaluation)

## 证据窗口去重与补充

原提交配置使用查询扩展、BM25、Cross-Encoder 和排名前八的主块及其相邻块。仓库的错误分析记录了 16 道证据窗口缺少正确引用文档的题，以及 CrossPaper 31.6% 和 Reconcile 27.3% 的错误率。此前直接按文档去重会改变主块选择，且与重排器配合时曾降分。 [实验记录](EXPERIMENTS.md) · [赛题报告](../WRITEUP.md)

`top_chunks_dedup` 保留前八个主块的排名。一个邻块若已经是主块，或同一邻块片段已在其他窗口展示，便省略该份文本。对剩余重排候选按排名遍历，每篇新文档最多补入一个完整块。证据正文和邻接标签的总词数控制在同题原窗口的范围内，两种策略共用同一批重排候选。 [实验配置](../configs/aug_expansion_dedup.yaml) · [实现](../src/rag/evidence.py)

去重可能把相邻文本分到两个证据条目，补入的文档也可能增加无关信息。覆盖指标衡量生成模型是否有机会读到所需文献，实际得分还取决于它是否找对段落、算对答案并且只引用有支撑的文献。

## 复现

按 README 准备官方数据、固定版本的文献和索引，然后用同一份 dev 切分、生成模型及温度进行对照。首先比较相同候选上的 gold 文档召回、全引用覆盖率、候选文档数和证据词数。`all_gold` 是所有 gold 文档均进入窗口的题目占比。`CrossPaper` 和 `Reconcile` 取自公开训练集的标注，只在评估时分组。其后用官方 `Score.py` 对照两套预测的 WattBot Score 与分项。 [复现入口](../README.md#复现)

```bash
python scripts/compare_evidence.py --config configs/aug_expansion_v3.yaml --split dev
python scripts/run_eval.py --config configs/aug_expansion_v3.yaml --split dev
python scripts/run_eval.py --config configs/aug_expansion_dedup.yaml --split dev
```

比较两轮 `score_output.txt` 的整体得分和答案值、引用 F1、拒答分项，以及 CrossPaper、Reconcile 和 Math 切片。生成费用以模型返回的 token 计量口径为准。若要进一步优化派生计算，可以在独立实验中让模型输出带来源和单位的操作数，再用确定性运算执行换算与算术，重点验证 Math 分项。

## 本地验证

在 6 篇自建文档的 13 道可答题上使用模拟查询扩展和本地 Cross-Encoder，对照窗口平均覆盖 4.46 篇文档，正文 8,498 词。去重窗口平均覆盖 6.00 篇，正文 6,007 词，减少 29.3%。两组的标注文档覆盖率均为 100%。4 道自建测试题使用模拟生成服务，评测与提交入口的预测逐行一致，提交格式校验通过。

官方增益需要具备官方数据、评分器和真实生成模型的环境验证。仓库按比赛规则仅公开代码、配置与汇总指标。 [比赛规则](https://www.kaggle.com/competitions/WattBot2026/rules)
