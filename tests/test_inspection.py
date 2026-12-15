import json

import pytest

from scripts.ask import inspect_question
from src.rag import grounded, llm
from src.rag.pipeline import QAPipeline
from src.schemas import Chunk, Hit
from src.sparse import bm25


def test_inverted_index_keeps_repeats_boundary_ties_and_sparse_postings():
    chunks = [Chunk(str(i), "doc", f"station site{i} region{i % 8} category{i % 3}") for i in range(100)]
    bm25.build(chunks)
    indexed = bm25.InvertedBM25(chunks)
    for q in ("station station site37", "region3 category1", "unknown", "site22 site22 site45", ""):
        for k in (0, 3, 50, 100, 150):
            assert indexed.retrieve(q, k) == bm25.retrieve(q, k)


def test_grounded_citations_recover_original_passages_and_pages(monkeypatch):
    chunks = [Chunk(f"{ref}:0", ref, text, 1, 2) for ref, text in (
        ("a", "Solar demand was 60 MW."), ("b", "Wind demand was 40 MW."),
        ("c", "Survey methodology"), ("d", "Field notes"), ("e", "Glossary"))]
    cfg = {"retrieval": {"method": "bm25_indexed", "top_k": 5, "evidence_strategy": "ranked_passages"},
           "rerank": {"enabled": True, "method": "lexical"}, "generation": {"reader": "grounded"}}
    pipe = QAPipeline(cfg, chunks)
    monkeypatch.setattr(grounded, "chat", lambda *a, **kw: json.dumps(
        {"value": "100", "passages": [1, 2, 1], "explanation": "60 + 40 = 100 MW."}))
    result = inspect_question(pipe, {}, "solar wind demand", "MW")
    assert result["answer"]["citation_ref_ids"] == ["a", "b"]
    assert all(p["quote_found_in_anchor"] and p["anchor_pages"] == [2, 3] for p in result["passages"])
    assert result["answer"]["evidence"] == "Solar demand was 60 MW. | Wind demand was 40 MW."


@pytest.mark.parametrize("ids", [[], [0], [2], [True], ["1"], [1, 10]])
def test_invalid_passage_ids_never_become_citations(monkeypatch, ids):
    monkeypatch.setattr(grounded, "chat", lambda *a, **kw: json.dumps(
        {"value": "5", "passages": ids, "explanation": "A stated measurement."}))
    ans = grounded.read_grounded("question", [Hit("r:0", "r", 2, 1)], {"r:0": "5 MW"}, "MW")
    assert ans.is_blank and not ans.citation_ref_ids and ans.unit == "MW"


def test_cache_discriminates_structured_responses():
    assert llm._cache_key("x", [], 0, 256) != llm._cache_key("x", [], 0, 256, {"type": "object"})


@pytest.mark.parametrize("first,second,expected,calls", [
    ("4", "7", "4", 1),
    ("is_blank", "7", "7", 2),
    ("is_blank", "is_blank", "is_blank", 2),
    ("malformed", "7", "7", 2),
])
def test_retry_preserves_the_evidence_used_for_the_final_answer(monkeypatch, first, second, expected, calls):
    chunks = [Chunk("a:0", "a", "Wind load was 4 MW."), Chunk("b:0", "b", "Solar load was 7 MW.")]
    cfg = {"retrieval": {"method": "bm25_indexed", "top_k": 2},
           "generation": {"reader": "grounded", "retry_chunks": 2}}
    pipe = QAPipeline(cfg, chunks)
    hits = [Hit("a:0", "a", 2, 1)]
    monkeypatch.setattr(pipe.retriever, "retrieve", lambda *a, **kw: [*hits, Hit("b:0", "b", 1, 2)])
    requests = []

    def respond(messages, **kwargs):
        requests.append(messages)
        value = first if len(requests) == 1 else second
        if value == "malformed":
            return "bad JSON"
        return json.dumps({"value": value, "passages": [len(requests)], "explanation": "Stated load."})

    monkeypatch.setattr(grounded, "chat", respond)
    ans, shown, texts = pipe.read_with_retry("Solar load?", hits, {"a:0": "4 MW."}, "MW")
    assert len(requests) == calls and ans.value == expected
    assert [h.chunk_id for h in shown] == list(texts)
    if expected == "7":
        assert ans.citation_ref_ids == ["b"] and ans.evidence == texts["b:0"]
    if expected == "is_blank":
        assert not ans.citation_ref_ids


@pytest.mark.parametrize("raw,expected", [("17%", "17"), ("1.2 to 4.5 percent", "(1.2,4.5)"), ("GW", "is_blank")])
def test_unit_echo_and_range(monkeypatch, raw, expected):
    monkeypatch.setattr(grounded, "chat", lambda *a, **kw: json.dumps(
        {"value": raw, "passages": [1], "explanation": "Reading from the source."}))
    result = grounded.read_grounded("What share?", [Hit("a", "doc", 1, 1)], {"a": "source"}, "percent")
    assert result.value == expected


def test_recover_unique_measurement_or_refuse_conflicting_readings(monkeypatch):
    monkeypatch.setattr(grounded, "chat", lambda *a, **kw: json.dumps(
        {"value": "GWh", "passages": [1], "explanation": "Misread unit."}))
    hits = [Hit("r:0", "r", 2, 1)]
    texts = {"r:0": "Orion pump demand reached 1,250 kW."}
    question = "What was the Orion pump demand?"
    answer = grounded.read_grounded(question, hits, texts, "kW")
    assert answer.value == "1250" and answer.evidence == texts["r:0"]
    texts["r:0"] += " Orion pump demand reached 500 kW."
    assert grounded.read_grounded(question, hits, texts, "kW").is_blank
