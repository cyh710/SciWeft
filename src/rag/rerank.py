"""Cross-Encoder 重排（M5）：对召回候选联合编码精排。

- 输入检索层的 top_k 候选（chunk 全文），输出重排后的前 top_k_after；
- 模型 lazy 加载；批量推理；CPU 可跑（MiniLM-L-6 约几十 ms/对）；
- 分数替换为重排分，rank 重排后重编——下游证据选择无感知。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from math import fsum, log1p
import re
from sys import intern

from src.schemas import Chunk, Hit
from src.sparse.bm25 import TOKEN_RE

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # 可换 BAAI/bge-reranker-base（更强，CPU 慢 3-5 倍）
_models: dict[str, object] = {}
_WORD = re.compile(r"\S+")


class LexicalReranker:
    """用局部窗口内查询词的 IDF 总和重排，共享排名时保留召回顺序。"""

    def __init__(self, chunks: list[Chunk], context_words: int = 0):
        if not isinstance(context_words, int) or context_words < 0:
            raise ValueError("rerank.context_words must be a nonnegative integer")
        self.context_words = context_words
        self.windows: dict[str, list[tuple[str, frozenset[str]]]] = {}
        document_frequency: Counter[str] = Counter()
        for chunk in chunks:
            windows = self._windows(chunk.text)
            self.windows[chunk.chunk_id] = windows
            document_frequency.update(set().union(*(terms for _, terms in windows)))
        # Robertson IDF with positive smoothing. Each chunk counts once per term.
        self.idf = {term: log1p((len(chunks) - count + 0.5) / (count + 0.5))
                    for term, count in document_frequency.items()}

    def _windows(self, text: str) -> list[tuple[str, frozenset[str]]]:
        # Slice the original string to preserve numbers, punctuation and internal whitespace.
        words = list(_WORD.finditer(text))
        if not words:
            return [(text, frozenset())]
        windows = []
        for start in range(0, max(1, len(words) - 24), 24):
            end = min(start + 48, len(words))
            passage = text[words[start].start():words[end - 1].end()]
            terms = frozenset(intern(term) for term in TOKEN_RE.findall(passage.lower()))
            if self.context_words:
                left = max(start - self.context_words, 0)
                right = min(end + self.context_words, len(words))
                passage = text[words[left].start():words[right - 1].end()]
            windows.append((passage, terms))
        return windows

    def rerank(self, query: str, hits: list[Hit], top_k_after: int = 8) -> list[Hit]:
        terms = set(TOKEN_RE.findall(query.lower())) & self.idf.keys()
        rescored = []
        for hit in hits:
            windows = self.windows.get(hit.chunk_id)
            if windows is None:
                windows = self._windows(hit.snippet)
            best_score, best_passage = -1.0, ""
            for passage, passage_terms in windows:
                score = fsum(self.idf[term] for term in terms & passage_terms)
                if score > best_score:
                    best_score, best_passage = score, passage
            rescored.append(replace(hit, score=best_score, snippet=best_passage))
        rescored.sort(key=lambda hit: hit.score, reverse=True)
        selected = rescored[:top_k_after]
        for rank, hit in enumerate(selected, 1):
            hit.rank = rank
        return selected


def _get_model(name: str | None = None):
    key = name or MODEL_NAME
    if key not in _models:
        from sentence_transformers import CrossEncoder
        _models[key] = CrossEncoder(key)
    return _models[key]


def rerank(query: str, hits: list[Hit], chunks_by_id: dict[str, Chunk],
           top_k_after: int = 8, max_chars: int = 4000,
           model_name: str | None = None) -> list[Hit]:
    """对 hits 重排并返回前 top_k_after。文本截断到 max_chars 控制延迟。"""
    if not hits:
        return hits
    model = _get_model(model_name)
    pairs = [(query, chunks_by_id[h.chunk_id].text[:max_chars] if h.chunk_id in chunks_by_id else h.snippet)
             for h in hits]
    scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
    rescored = [
        Hit(chunk_id=h.chunk_id, ref_id=h.ref_id, score=float(s), rank=0, snippet=h.snippet)
        for h, s in zip(hits, scores)
    ]
    rescored.sort(key=lambda x: -x.score)
    for i, h in enumerate(rescored):
        h.rank = i + 1
    return rescored[:top_k_after]
