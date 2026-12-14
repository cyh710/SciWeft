from src.rag import pipeline
from src.rag.rerank import LexicalReranker
from src.schemas import Chunk, Hit


def test_co_located_terms_outrank_scattered_occurrences():
    chunks = [Chunk("a:0", "a", "turbine " + "filler " * 80 + "capacity"),
              Chunk("b:0", "b", "the turbine has a rated capacity")]
    hits = [Hit(chunk.chunk_id, chunk.ref_id, 1.5, rank, chunk.text[:12])
            for rank, chunk in enumerate(chunks, 1)]
    ranker = LexicalReranker(chunks)

    top = ranker.rerank("turbine capacity", hits, top_k_after=1)
    assert [h.chunk_id for h in top] == ["b:0"]
    assert top[0].rank == 1 and top[0].snippet == chunks[1].text
    assert hits[1].score == 1.5 and hits[1].rank == 2

    tied = ranker.rerank("completely unseen", hits)
    assert [h.chunk_id for h in tied] == ["a:0", "b:0"]
    assert ranker.rerank("turbine", [], top_k_after=4) == []


def test_best_snippet_preserves_a_late_quote_and_unit_verbatim():
    quote = "The TURBINE capacity:  24.70 MW (rated)."
    text = "Introduction. " * 70 + quote
    chunk = Chunk("a:0", "a", text)
    hit = Hit("a:0", "a", 1.0, 1, "Introduction.")
    best = LexicalReranker([chunk]).rerank("turbine capacity", [hit])[0]
    assert best.snippet in text and quote in best.snippet
    assert len(best.snippet.split()) <= 48


def test_fast_pipeline_answers_new_queries_without_neural_reranking(monkeypatch):
    def unexpected_model(*args, **kwargs):
        raise AssertionError("unexpected Cross-Encoder call")

    monkeypatch.setattr(pipeline, "rerank", unexpected_model)
    chunks = [Chunk("a:0", "a", "The seasonal turbine capacity doubles."),
              Chunk("b:0", "b", "Pump discharge rates per cycle."),
              Chunk("c:0", "c", "A cooling circuit was tested on site.")]
    config = {"retrieval": {"method": "bm25", "top_k": 3},
              "rerank": {"enabled": True, "method": "lexical", "top_k_after": 1}}
    pipe = pipeline.QAPipeline(config, chunks)
    assert [h.ref_id for h in pipe.retrieve("seasonal turbine")] == ["a"]
    assert [h.ref_id for h in pipe.retrieve("pump discharge")] == ["b"]
