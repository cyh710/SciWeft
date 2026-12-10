"""在同一批重排候选上对照两种证据窗口，输出文档覆盖与证据正文词数。

默认使用 dev 标注题与最终提交配置。启用 Expansion 时会调用增强模型或读缓存，
评估不会调用答案生成模型。结果只包含汇总指标。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_retrieval_eval import load_chunks
from src.eval.retrieval_metrics import parse_gold_ref_ids
from src.rag.evidence import select_evidence
from src.rag.pipeline import QAPipeline

STRATEGIES = ("top_chunks", "top_chunks_dedup")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/aug_expansion_v3.yaml")
    parser.add_argument("--split", choices=("train", "dev", "all"), default="dev")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO / args.config).read_text(encoding="utf-8"))
    raw = REPO / cfg["data"]["raw_dir"]
    processed = REPO / cfg["data"]["processed_dir"]
    questions = pd.read_csv(raw / "train_QA.csv", encoding="utf-8-sig")
    if args.split != "all":
        splits = pd.read_csv(processed / "split.csv", encoding="utf-8-sig")
        ids = splits.loc[splits["split"] == args.split, "id"]
        questions = questions[questions["id"].isin(ids)]

    pipe = QAPipeline(cfg, load_chunks(processed / "chunks.jsonl"), cache_dir=REPO / "data" / "cache")
    evidence_options = dict(pipe.ev_cfg)
    evidence_options.pop("strategy")
    rows = []
    for question in questions.itertuples(index=False):
        gold = set(parse_gold_ref_ids(question.ref_id))
        if not gold:
            continue
        hits = pipe.retrieve(question.question)
        for strategy in STRATEGIES:
            selected, texts = select_evidence(hits, pipe.chunks_by_id, strategy=strategy, **evidence_options)
            refs = {hit.ref_id for hit in selected}
            rows.append({
                "strategy": strategy,
                "gold_recall": len(gold & refs) / len(gold),
                "all_gold": gold <= refs,
                "candidate_docs": len(refs),
                "evidence_words": sum(len(text.split()) for text in texts.values()),
                "multiple_gold_refs": len(gold) > 1,
                "CrossPaper": getattr(question, "CrossPaper", 0),
                "Reconcile": getattr(question, "Reconcile", 0),
            })

    if not rows:
        parser.error(f"{args.split} 没有带 gold 引用的题")
    results = pd.DataFrame(rows)
    groups = {"answerable": results, "multiple_gold_refs": results[results["multiple_gold_refs"]]}
    for flag in ("CrossPaper", "Reconcile"):
        groups[flag] = results[pd.to_numeric(results[flag], errors="coerce").eq(1)]
    metrics = ["gold_recall", "all_gold", "candidate_docs", "evidence_words"]
    report = {"config": args.config, "split": args.split, "groups": {}}
    for name, group in groups.items():
        count = len(group) // len(STRATEGIES)
        report["groups"][name] = {
            "n_questions": count,
            **group.groupby("strategy")[metrics].mean().round(4).to_dict("index"),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
