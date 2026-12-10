"""Retrievers: question text in, ranked chunks out.

Four modes, so each can be evaluated against the others:
  dense          vector search only (bge embeddings in Chroma), the M2-M4 behaviour
  bm25           keyword search only
  hybrid         both, merged with Reciprocal Rank Fusion (RRF)
  hybrid_rerank  both; ALL candidates of both lists are re-ordered by a cross-encoder
                 (no averaging of ranks: the reranker reads each candidate and decides)

Whatever the mode, SearchResult.score is always the COSINE similarity between
the question and the chunk. The pipeline's refusal threshold (MIN_SCORE) was
tuned on cosine scores, so it keeps working unchanged. The ORDER of the results
comes from the mode (for hybrid: the RRF ranking).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal, Protocol

import numpy as np

from retrieval.bm25 import BM25Index
from retrieval.reranker import Reranker, rerank
from retrieval.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
MODES: tuple[RetrievalMode, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


class QueryEmbedder(Protocol):
    def embed_query(self, query: str) -> np.ndarray: ...


class Retriever(Protocol):
    def retrieve(self, query: str, k: int, where: dict[str, Any] | None = None) -> list[SearchResult]: ...


def rrf_fuse(rankings: Sequence[Sequence[str]], rrf_k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: merge several ranked lists of ids into one.

    Each list gives an id 1 / (rrf_k + rank) points (rank starts at 1); points are
    summed over the lists. An id ranked well in BOTH lists beats one ranked first
    in only one list. Only ranks are used, never raw scores, so BM25 scores (0-30)
    and cosine scores (0-1) never have to be made comparable.

    rrf_k = 60 is the value from the original paper (Cormack et al., 2009): it
    damps the gap between rank 1 and rank 2 so one list cannot dominate.
    Ties keep the order in which ids were first seen.
    """
    points: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            points[item] = points.get(item, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(points.items(), key=lambda kv: kv[1], reverse=True)


class DenseRetriever:
    """Vector search only: embed the question, ask Chroma for the nearest chunks."""

    def __init__(self, embedder: QueryEmbedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int, where: dict[str, Any] | None = None) -> list[SearchResult]:
        return self.store.search(self.embedder.embed_query(query), k=k, where=where)


class HybridRetriever:
    """BM25 and/or vector search over one collection.

    At start-up it loads all chunks and their vectors from Chroma once, to build
    the BM25 index and to score any chunk by cosine without asking Chroma again.
    If the collection is re-indexed, create a new retriever.
    """

    def __init__(
        self,
        embedder: QueryEmbedder,
        store: VectorStore,
        mode: Literal["bm25", "hybrid", "hybrid_rerank"] = "hybrid",
        candidates: int = 20,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
    ) -> None:
        """
        Args:
            candidates: how many results each search contributes before fusion/reranking.
                More candidates = better chance the right chunk is in either list
                (and, with a reranker, more pairs to score: slower).
            rrf_k: the RRF constant (see rrf_fuse).
            reranker: required for mode "hybrid_rerank".
        """
        if mode not in ("bm25", "hybrid", "hybrid_rerank"):
            raise ValueError(f"mode must be 'bm25', 'hybrid' or 'hybrid_rerank', got {mode!r}")
        if mode == "hybrid_rerank" and reranker is None:
            raise ValueError("mode 'hybrid_rerank' needs a reranker")
        self.embedder = embedder
        self.store = store
        self.mode = mode
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.chunks, self.embeddings = store.all_chunks()
        self.position = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.bm25 = BM25Index(self.chunks)
        logger.info("BM25 index built over %d chunks", len(self.chunks))

    def retrieve(self, query: str, k: int, where: dict[str, Any] | None = None) -> list[SearchResult]:
        if not self.chunks:
            return []
        n = max(k, self.candidates)
        q = self.embedder.embed_query(query)
        keyword_ids = [self.chunks[i].chunk_id for i, _ in self.bm25.search(query, n, where)]

        if self.mode == "bm25":
            return [self._with_cosine(chunk_id, q) for chunk_id in keyword_ids[:k]]

        vector_ids = [r.chunk_id for r in self.store.search(q, k=n, where=where)]
        # RRF order. For hybrid_rerank it only sets the candidate order (and breaks
        # ties); the union of both lists, up to 2 x candidates chunks, is reranked.
        fused = [chunk_id for chunk_id, _ in rrf_fuse([vector_ids, keyword_ids], self.rrf_k)]
        if self.mode == "hybrid":
            return [self._with_cosine(chunk_id, q) for chunk_id in fused[:k]]

        assert self.reranker is not None
        candidates = [self._with_cosine(chunk_id, q) for chunk_id in fused]
        return rerank(self.reranker, query, candidates, k)

    def _with_cosine(self, chunk_id: str, q: np.ndarray) -> SearchResult:
        i = self.position[chunk_id]
        # Vectors are normalised to length 1, so cosine similarity = dot product.
        return replace(self.chunks[i], score=float(self.embeddings[i] @ q))


def make_retriever(
    mode: str,
    embedder: QueryEmbedder,
    store: VectorStore,
    candidates: int = 20,
    rrf_k: int = 60,
    reranker: Reranker | None = None,
) -> Retriever:
    if mode == "dense":
        return DenseRetriever(embedder, store)
    if mode in ("bm25", "hybrid", "hybrid_rerank"):
        return HybridRetriever(
            embedder, store, mode=mode, candidates=candidates, rrf_k=rrf_k, reranker=reranker
        )
    raise ValueError(f"Unknown retrieval mode {mode!r}; choose one of {MODES}")
