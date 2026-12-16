"""Inspect the evidence and answer for a single question."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_retrieval_eval import load_chunks
from src.rag.evidence import select_evidence
from src.rag.pipeline import QAPipeline


def inspect_question(pipe, metadata, question, unit, retrieve_only=False):
    start = perf_counter()
    hits = pipe.retrieve(question, expand=not retrieve_only)
    selected, texts = select_evidence(hits, pipe.chunks_by_id, **pipe.ev_cfg)
    ready = perf_counter()
    answer = None
    if not retrieve_only:
        answer, selected, texts = pipe.read_with_retry(question, selected, texts, unit)
    end = perf_counter()
    cited = set(answer.citation_ref_ids) if answer else set()
    quotes = []
    if answer and not answer.is_blank:
        quotes = [" ".join(q.split()) for q in answer.evidence.split(" | ") if q.strip() and q != "see evidence"]
    passages = []
    for hit in selected:
        chunk = pipe.chunks_by_id[hit.chunk_id]
        doc = metadata.get(hit.ref_id, {})
        text = texts[hit.chunk_id]
        # A neighboring excerpt may extend beyond the anchor's page range.
        match = hit.ref_id in cited and any(
            quote in " ".join(chunk.text.split()) and quote in " ".join(text.split()) for quote in quotes
        )
        passages.append({
            "rank": hit.rank, "score": hit.score, "ref_id": hit.ref_id,
            "title": doc.get("title", ""), "url": doc.get("url", ""),
            "chunk_id": hit.chunk_id, "anchor_pages": [chunk.page_start + 1, chunk.page_end + 1],
            "cited_document": hit.ref_id in cited, "quote_found_in_anchor": match, "text": text,
        })
    return {
        "question": question, "answer": vars(answer) if answer else None,
        "retrieval_ms": round((ready - start) * 1000, 2),
        "reader_ms": round((end - ready) * 1000, 2),
        "evidence_words": sum(len(t.split()) for t in texts.values()), "passages": passages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--unit", default="")
    parser.add_argument("--config", default="configs/fast_local.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--retrieve-only", action="store_true", help="只使用本地检索与重排，跳过 API 扩展和生成")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--show", type=int, default=3, help="至少显示排名靠前的这些片段，并显示被引用文档的片段")
    args = parser.parse_args()
    if not args.question.strip() or args.show < 0:
        parser.error("请提供问题并确保 --show 非负")
    cfg = yaml.safe_load((REPO / args.config).read_text(encoding="utf-8"))
    raw = args.data_root / "raw" if args.data_root else REPO / cfg["data"]["raw_dir"]
    processed = args.data_root / "processed" if args.data_root else REPO / cfg["data"]["processed_dir"]
    with (raw / "metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
        metadata = {row["id"]: row for row in csv.DictReader(stream)}
    pipe = QAPipeline(cfg, load_chunks(processed / "chunks.jsonl"), REPO / "data/cache")
    report = inspect_question(pipe, metadata, args.question, args.unit, args.retrieve_only)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    answer = report["answer"]
    if answer:
        print("拒答" if answer["is_blank"] else answer["answer_text"])
        print(answer["explanation"])
        if answer["citation_ref_ids"]:
            print("文档引用", ", ".join(answer["citation_ref_ids"]))
            print("模型或抽取器给出的证据", answer["evidence"])
    print(f"检索与证据组装 {report['retrieval_ms']} ms  阅读 {report['reader_ms']} ms  证据 {report['evidence_words']} 词")
    for i, passage in enumerate(report["passages"]):
        if i >= args.show and not passage["cited_document"]:
            continue
        lo, hi = passage["anchor_pages"]
        state = "引用文档" if passage["cited_document"] else "检索候选"
        if passage["quote_found_in_anchor"]:
            state += " · 引文原文匹配"
        print(f"\n[{passage['rank']}] {state} · {passage['chunk_id']} · 主块页码 {lo}–{hi}")
        print(passage["title"], passage["url"])
        print(passage["text"])


if __name__ == "__main__":
    main()
