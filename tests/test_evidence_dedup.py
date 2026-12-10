from src.rag.evidence import select_evidence
from src.schemas import Chunk, Hit


def _inputs(texts, *ranked_ids):
    chunks = {cid: Chunk(cid, cid.rsplit(":", 1)[0], text) for cid, text in texts.items()}
    hits = [Hit(cid, chunks[cid].ref_id, 1.0, rank) for rank, cid in enumerate(ranked_ids, 1)]
    return hits, chunks


def test_dedup_preserves_anchors_and_adds_a_new_document_within_baseline_words():
    hits, chunks = _inputs(
        {"a:0": "core alpha", "a:1": "core beta", "a:2": "neighbor gamma",
         "b:0": "another paper", "b:1": "same paper", "c:0": "another candidate too long to fit now"},
        "a:0", "a:1", "a:2", "b:0", "b:1", "c:0",
    )
    _, baseline = select_evidence(hits, chunks, strategy="top_chunks", n_evidence=2)
    selected, texts = select_evidence(hits, chunks, strategy="top_chunks_dedup", n_evidence=2)

    assert selected == [hits[0], hits[1], hits[3]]
    assert list(texts) == [hit.chunk_id for hit in selected]
    for phrase in ("core alpha", "core beta", "neighbor gamma", "another paper"):
        assert "\n".join(texts.values()).count(phrase) == 1
    assert sum(len(text.split()) for text in texts.values()) <= sum(len(text.split()) for text in baseline.values())


def test_shared_neighbor_is_deduplicated_only_when_same_passage_is_present():
    hits, chunks = _inputs({"a:0": "first", "a:1": "head middle tail", "a:2": "last"}, "a:0", "a:2")
    _, whole = select_evidence(hits, chunks, strategy="top_chunks_dedup")
    _, partial = select_evidence(hits, chunks, strategy="top_chunks_dedup", neighbor_words=1)

    assert "\n".join(whole.values()).count("head middle tail") == 1
    assert "head" in partial["a:0"]
    assert "tail" in partial["a:2"]


def test_no_duplicate_words_means_no_backfill():
    hits, chunks = _inputs({"a:0": "first", "a:1": "second", "b:0": "third"}, "a:0", "a:1", "b:0")
    options = {"n_evidence": 2, "keep_neighbors": False}
    assert select_evidence(hits, chunks, strategy="top_chunks_dedup", **options) == select_evidence(
        hits, chunks, strategy="top_chunks", **options,
    )


def test_word_cap_does_not_keep_unshown_citations_or_overrun_with_truncation_marker():
    hits, chunks = _inputs(
        {"a:0": "preceding text", "a:1": "one two three", "a:2": "four", "b:0": "five"}, "a:1", "a:2", "b:0",
    )
    selected, texts = select_evidence(hits, chunks, strategy="top_chunks_dedup", n_evidence=2, max_total_words=2)
    assert selected == [hits[0]]
    assert texts == {"a:1": "one [...truncated...]"}
