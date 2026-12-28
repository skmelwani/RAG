"""Tests for BM25, Reciprocal Rank Fusion, Python-side filters and the retrievers.

The retriever tests use a real (temporary) Chroma collection with the keyword-count
fake embedder from test_vector_store, so they are fast and need no model.
"""

from __future__ import annotations

import numpy as np
import pytest

from retrieval.bm25 import BM25Index, tokenize
from retrieval.reranker import CrossEncoderReranker, rerank
from retrieval.retriever import DenseRetriever, HybridRetriever, make_retriever, rrf_fuse
from retrieval.vector_store import SearchResult, VectorStore, make_filter, matches_where
from test_vector_store import FakeEmbedder, make_chunk


def sr(chunk_id: str, text: str, doc_id: str = "d", category: str = "c") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id, text=text, doc_id=doc_id, title="T", category=category, page=1, score=0.0
    )


# ---------- tokenizer ----------


def test_tokenize_lowercases_splits_and_drops_stopwords():
    assert tokenize("Rule 11(a) of the EU MDR") == ["rule", "11", "eu", "mdr"]
    assert tokenize("IEC-62304, SBOMs!") == ["iec", "62304", "sboms"]
    assert tokenize("") == []


# ---------- BM25 ----------


@pytest.fixture
def bm25():
    return BM25Index(
        [
            sr("a", "fuzz testing sends malformed data to the device"),
            sr("b", "the device must be safe and the device must perform"),
            sr("c", "penetration testing of the device"),
            sr("d", "clinical evaluation of the device", category="eu"),
        ]
    )


def test_bm25_rare_word_beats_common_word(bm25):
    # "device" is in every chunk (low IDF); "fuzz" only in one (high IDF).
    hits = bm25.search("fuzz device", k=4)
    assert hits[0][0] == 0
    assert bm25.idf["fuzz"] > bm25.idf["device"]


def test_bm25_never_returns_zero_score_chunks(bm25):
    assert bm25.search("malformed", k=4) == [(0, pytest.approx(bm25.scores("malformed")[0]))]
    assert bm25.search("unknownword", k=4) == []
    assert bm25.search("the of", k=4) == []  # stopwords only


def test_bm25_term_frequency_saturates(bm25):
    # Chunk b says "device" twice, but repetition adds less than linearly.
    s = bm25.scores("device")
    assert s[1] > s[2]
    assert s[1] < 2 * s[2]


def test_bm25_respects_filter(bm25):
    hits = bm25.search("device", k=4, where=make_filter(category="eu"))
    assert [i for i, _ in hits] == [3]


def test_bm25_empty_index():
    assert BM25Index([]).search("anything", k=3) == []


# ---------- filters in Python ----------


def test_matches_where_supports_make_filter_output():
    meta = {"doc_id": "mdr", "category": "eu_regulation"}
    assert matches_where(meta, None)
    assert matches_where(meta, make_filter(category="eu_regulation"))
    assert not matches_where(meta, make_filter(category="fda_guidance"))
    assert matches_where(meta, make_filter(category=["fda_guidance", "eu_regulation"]))
    assert matches_where(meta, make_filter(category="eu_regulation", doc_id="mdr"))
    assert not matches_where(meta, make_filter(category="eu_regulation", doc_id="other"))


def test_matches_where_rejects_unknown_operator():
    with pytest.raises(ValueError):
        matches_where({"page": 3}, {"page": {"$gt": 1}})


# ---------- RRF ----------


def test_rrf_rewards_agreement_between_lists():
    # "b" is 2nd in both lists; "a" and "c" are 1st in one list and absent from the other.
    fused = rrf_fuse([["a", "b"], ["c", "b"]], rrf_k=60)
    assert fused[0][0] == "b"
    assert fused[0][1] == pytest.approx(2 / 62)
    assert {fused[1][0], fused[2][0]} == {"a", "c"}


def test_rrf_ties_keep_first_seen_order():
    assert [i for i, _ in rrf_fuse([["x"], ["y"]])] == ["x", "y"]


def test_rrf_empty():
    assert rrf_fuse([[], []]) == []


# ---------- retrievers on a real temporary Chroma collection ----------


@pytest.fixture
def indexed(tmp_path):
    store = VectorStore(tmp_path / "chroma", "test_chunks", "fake-model")
    chunks = [
        make_chunk("fda", 0, "cybersecurity cybersecurity controls"),
        make_chunk("fda", 1, "software documentation software"),
        make_chunk("mdr", 0, "classification rules for software", category="eu_regulation"),
        # "sbom" is not in the fake embedder's vocabulary: vectors cannot find this chunk, BM25 can.
        make_chunk("fda", 2, "sbom component list"),
    ]
    embedder = FakeEmbedder()
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    return embedder, store


def test_all_chunks_returns_texts_and_vectors_in_same_order(indexed):
    _, store = indexed
    chunks, vectors = store.all_chunks()
    assert len(chunks) == len(vectors) == 4
    assert vectors.shape[1] == 4  # the fake embedder's vocabulary size


def test_bm25_retriever_finds_exact_term_vectors_miss(indexed):
    embedder, store = indexed
    # The vector of "sbom software" points at "software"; the rare word "sbom" wins in BM25.
    dense = DenseRetriever(embedder, store).retrieve("sbom software", k=1)
    keyword = HybridRetriever(embedder, store, mode="bm25").retrieve("sbom software", k=1)
    assert dense[0].chunk_id == "fda-p1-c1"
    assert keyword[0].chunk_id == "fda-p1-c2"


def test_hybrid_scores_are_cosine_not_rrf(indexed):
    embedder, store = indexed
    hybrid = HybridRetriever(embedder, store, mode="hybrid").retrieve("cybersecurity", k=4)
    dense = {r.chunk_id: r.score for r in DenseRetriever(embedder, store).retrieve("cybersecurity", k=4)}
    assert hybrid[0].chunk_id == "fda-p1-c0"  # first in both lists
    for r in hybrid:
        assert r.score == pytest.approx(dense[r.chunk_id], abs=1e-5)


def test_hybrid_respects_filter(indexed):
    embedder, store = indexed
    results = HybridRetriever(embedder, store).retrieve("software", k=4, where=make_filter("eu_regulation"))
    assert [r.doc_id for r in results] == ["mdr"]


def test_make_retriever_modes(indexed):
    embedder, store = indexed
    assert isinstance(make_retriever("dense", embedder, store), DenseRetriever)
    assert make_retriever("bm25", embedder, store).mode == "bm25"
    with pytest.raises(ValueError):
        make_retriever("magic", embedder, store)


def test_hybrid_on_empty_store(tmp_path):
    store = VectorStore(tmp_path / "chroma", "empty", "fake-model")
    assert HybridRetriever(FakeEmbedder(), store).retrieve("anything", k=3) == []


# ---------- reranking ----------


class KeywordReranker:
    """Fake cross-encoder: score = how often the text contains the word 'target'."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def scores(self, query, texts):
        self.calls.append((query, texts))
        return np.array([t.count("target") for t in texts], dtype=np.float32)


def test_rerank_orders_by_reranker_and_keeps_cosine_scores():
    cands = [
        SearchResult("a", "nothing", "d", "T", "c", 1, score=0.9),
        SearchResult("b", "target target", "d", "T", "c", 2, score=0.6),
        SearchResult("c", "target", "d", "T", "c", 3, score=0.7),
    ]
    out = rerank(KeywordReranker(), "q", cands, k=2)
    assert [r.chunk_id for r in out] == ["b", "c"]
    assert [r.score for r in out] == [0.6, 0.7]  # cosine kept for the refusal threshold
    assert rerank(KeywordReranker(), "q", [], k=2) == []


def test_hybrid_rerank_scores_the_union_of_both_lists(indexed):
    embedder, store = indexed
    fake = KeywordReranker()
    retriever = HybridRetriever(embedder, store, mode="hybrid_rerank", candidates=2, reranker=fake)
    retriever.retrieve("sbom software", k=1)
    query, texts = fake.calls[0]
    assert query == "sbom software"  # the raw question, not the bge query prefix
    assert "sbom component list" in texts  # found only by BM25
    assert "software documentation software" in texts  # found by vectors (and BM25)


def test_hybrid_rerank_needs_a_reranker(indexed):
    embedder, store = indexed
    with pytest.raises(ValueError):
        make_retriever("hybrid_rerank", embedder, store)


def test_cross_encoder_rejects_non_finite_scores():
    # Built without loading a model: only the NaN guard is under test.
    class NanModel:
        def predict(self, pairs, **kwargs):
            return [float("nan")] * len(pairs)

    r = CrossEncoderReranker.__new__(CrossEncoderReranker)
    r.model, r.model_name, r.batch_size = NanModel(), "fake", 4
    with pytest.raises(RuntimeError, match="non-finite"):
        r.scores("q", ["a", "b"])
