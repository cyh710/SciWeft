"""BM25 检索器（M2，rank-bm25）。"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.schemas import Chunk, Hit

TOKEN_RE = re.compile(r"[a-z0-9]+")

_bm25: BM25Okapi | None = None
_chunks: list[Chunk] | None = None


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class InvertedBM25:
    """Precompute the Okapi contribution of every (term, chunk) pair once."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.postings = {}
        tokens = [_tokenize(chunk.text) for chunk in chunks]
        if not any(tokens):
            return
        index = BM25Okapi(tokens)
        lengths = np.asarray(index.doc_len)
        norm = index.k1 * (1 - index.b + index.b * lengths / index.avgdl)
        # Group by term. Documents are appended in their original index order.
        groups = {term: ([], []) for term in index.idf}
        for i, counts in enumerate(index.doc_freqs):
            for term, count in counts.items():
                docs, counts_for_term = groups[term]
                docs.append(i)
                counts_for_term.append(count)
        for term, (docs, counts) in groups.items():
            ids = np.asarray(docs, dtype=np.intp)
            tf = np.asarray(counts)
            weight = index.idf[term] * (tf * (index.k1 + 1) / (tf + norm[ids]))
            # Dense addition is cheaper than gathering and scattering common terms.
            if len(ids) * 16 > len(chunks):
                dense = np.zeros(len(chunks))
                dense[ids] = weight
                self.postings[term] = (None, dense)
            else:
                self.postings[term] = (ids, weight)

    def retrieve(self, query: str, top_k: int = 50) -> list[Hit]:
        scores = np.zeros(len(self.chunks))
        for term in _tokenize(query):
            posting = self.postings.get(term)
            if posting is not None:
                ids, weight = posting
                if ids is None:
                    scores += weight
                else:
                    scores[ids] += weight
        if 0 < top_k < len(scores):
            cutoff = np.partition(scores, -top_k)[-top_k]
            # Include ties at the boundary in corpus order before sorting the shortlist.
            above = np.flatnonzero(scores > cutoff)
            tied = np.flatnonzero(scores == cutoff)[:top_k - len(above)]
            order = np.concatenate((above[np.argsort(-scores[above], kind="stable")], tied))
        else:
            order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            Hit(self.chunks[i].chunk_id, self.chunks[i].ref_id, float(scores[i]),
                rank, self.chunks[i].text[:200])
            for rank, i in enumerate(order, 1) if scores[i] > 0
        ]


def build(chunks: list[Chunk]) -> None:
    global _bm25, _chunks
    _chunks = chunks
    _bm25 = BM25Okapi([_tokenize(c.text) for c in chunks])


def retrieve(query: str, top_k: int = 50) -> list[Hit]:
    if _bm25 is None:
        raise RuntimeError("BM25 检索器未初始化，先调用 build()（python -O 下 assert 会剥离，故显式抛错）")
    scores = _bm25.get_scores(_tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
    return [
        Hit(chunk_id=_chunks[i].chunk_id, ref_id=_chunks[i].ref_id,
            score=float(scores[i]), rank=rank + 1, snippet=_chunks[i].text[:200])
        for rank, i in enumerate(order) if scores[i] > 0
    ]
