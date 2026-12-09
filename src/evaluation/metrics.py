"""Pure metric functions for the evaluation. No models, so they are easy to test.

Retrieval is scored at PAGE level: a retrieved chunk is relevant if its
(doc_id, page) is one of the gold pages of the question. Chunk ids would be
too strict (the chunking changes between 256 and 510 tokens; pages don't).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from retrieval.vector_store import SearchResult

GoldPages = set[tuple[str, int]]


def gold_pages(sources: Iterable[dict[str, Any]]) -> GoldPages:
    """[{"doc_id": "x", "pages": [3, 4]}] -> {("x", 3), ("x", 4)}"""
    return {(s["doc_id"], int(p)) for s in sources for p in s["pages"]}


def is_relevant(result: SearchResult, gold: GoldPages) -> bool:
    return (result.doc_id, result.page) in gold


def first_relevant_rank(results: Sequence[SearchResult], gold: GoldPages) -> int | None:
    """1-based rank of the first relevant result, or None if none is relevant."""
    for rank, r in enumerate(results, start=1):
        if is_relevant(r, gold):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Share of questions with at least one relevant result in the top k.

    (With one gold page per question this equals classic recall@k; with
    several gold pages it is the 'hit rate', the usual RAG definition.)
    """
    if not ranks:
        return math.nan
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: Sequence[int | None]) -> float:
    """Mean reciprocal rank: 1/rank of the first hit, 0 if no hit (within the searched depth)."""
    if not ranks:
        return math.nan
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def percentile(values: Sequence[float], p: float) -> float:
    """p-th percentile (0-100) with linear interpolation, like numpy's default."""
    if not values:
        return math.nan
    s = sorted(values)
    pos = (len(s) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mean(values: Iterable[float | None]) -> float:
    """Mean that ignores None (e.g. a judge call that failed to parse)."""
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else math.nan
