"""Compare ordered BM25 hits and wall time without invoking any generation model."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_retrieval_eval import load_chunks
from src.sparse import bm25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    chunks = load_chunks(args.data_root / "processed/chunks.jsonl")
    with (args.data_root / "raw/train_QA.csv").open(encoding="utf-8-sig", newline="") as stream:
        queries = [r["question"] for r in csv.DictReader(stream)]
    if not queries or args.repeat < 1:
        parser.error("Need queries and at least one run.")
    start = perf_counter()
    bm25.build(chunks)
    built = perf_counter()
    indexed = bm25.InvertedBM25(chunks)
    done = perf_counter()
    readers = {"scan": bm25, "indexed": indexed}
    elapsed = {name: [] for name in readers}
    for iteration in range(args.repeat):
        results = {}
        order = list(readers) if iteration % 2 == 0 else list(reversed(readers))
        for name in order:
            started = perf_counter()
            results[name] = [readers[name].retrieve(q, top_k=50) for q in queries]
            elapsed[name].append(perf_counter() - started)
        if results["scan"] != results["indexed"]:
            raise RuntimeError("BM25 ranks, scores or snippets differ.")
    medians = {name: statistics.median(times) for name, times in elapsed.items()}
    print(json.dumps({"n_queries": len(queries), "n_chunks": len(chunks), "repeat": args.repeat,
                      "identical_hits": True, "index_seconds": {"scan": built-start, "indexed": done-built},
                      "median_batch_seconds": medians, "query_speedup": medians["scan"]/medians["indexed"]},
                     indent=2))


if __name__ == "__main__":
    main()
