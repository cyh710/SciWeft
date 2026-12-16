"""Local, read-only evidence explorer for a synthetic corpus and an optional research index."""
import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.ask import inspect_question
from scripts.run_retrieval_eval import load_chunks
from src.rag.pipeline import QAPipeline


def load_corpus(root, config):
    cfg = yaml.safe_load((REPO / "configs" / config).read_text(encoding="utf-8"))
    chunks = load_chunks(root / "processed/chunks.jsonl")
    with (root / "raw/metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        metadata = {row["id"]: row for row in csv.DictReader(f)}
    return QAPipeline(cfg, chunks), metadata


class Handler(BaseHTTPRequestHandler):
    def send_body(self, content, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/":
            self.send_body((REPO / "scripts/demo.html").read_bytes(), "text/html")
        elif self.path == "/corpora":
            summary = {name: {"profile": pipe.cfg["run_name"],
                              "documents": len({c.ref_id for c in pipe.chunks_by_id.values()}),
                              "chunks": len(pipe.chunks_by_id)} for name, (pipe, _) in self.server.sources.items()}
            self.send_body(json.dumps(summary).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/ask" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 8192:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            pipe, metadata = self.server.sources[body["corpus"]]
            question, unit = body["question"].strip(), body["unit"].strip()
            if not question or len(question) > 2000 or len(unit) > 100:
                raise ValueError
        except (TypeError, ValueError, KeyError, AttributeError):
            return self.send_error(400)
        try:
            result = inspect_question(pipe, metadata, question, unit, body.get("retrieve") is True)
        except Exception as exc:
            self.log_error("Inference error: %s", type(exc).__name__)
            return self.send_body(b'{"error":"reader unavailable"}', status=503)
        self.send_body(json.dumps(result, ensure_ascii=False).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Optional research corpus with raw/ and processed/ folders")
    parser.add_argument("--config", default="deepseek_optimized.yaml", help="Research profile in configs/")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    sources = {"sample": load_corpus(REPO / "benchmarks/synthetic25", "fast_local.yaml")}
    if args.data_root:
        sources["research"] = load_corpus(args.data_root, args.config)
    with HTTPServer(("127.0.0.1", args.port), Handler) as http:
        http.sources = sources
        print(f"http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
