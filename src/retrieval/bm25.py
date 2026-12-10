"""BM25 keyword search, written out in full (no library) so every step is visible.

Why keyword search next to vectors? Embeddings match MEANING but blur exact
terms. Regulatory text is full of exact terms ("Rule 11", "fuzz testing",
"SBOM", "62304"), and a question naming one should find the chunk that
contains it. BM25 scores a chunk by:
  - how often it contains the query words (term frequency, with diminishing returns),
  - how rare each word is across all chunks (IDF: "fuzz" counts a lot, "device" little),
  - how long the chunk is (a match in a short chunk counts more).

The index lives in memory: 1,200 chunks take a few MB and build in well under a second.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from retrieval.vector_store import SearchResult, matches_where

_TOKEN = re.compile(r"[a-z0-9]+")

# Very common English words carry no meaning for search. A short list is enough:
# IDF already gives frequent words a weight near zero.
STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in into is it its
    may must of on or should such that the their them then there these this those to
    under was what when where which who why will with would""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on anything that is not a letter or digit, drop stopwords.

    "Rule 11(a) of the EU MDR" -> ["rule", "11", "eu", "mdr"]  ("a" is a stopword)
    """
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Okapi BM25 over a fixed list of chunks."""

    def __init__(self, chunks: list[SearchResult], k1: float = 1.5, b: float = 0.75) -> None:
        """
        Args:
            k1: how quickly repeated words stop adding score (term-frequency saturation).
            b: how strongly long chunks are penalised (0 = not at all, 1 = fully).
            1.5 and 0.75 are the standard defaults.
        """
        self.chunks = chunks
        self.k1, self.b = k1, b
        docs = [tokenize(c.text) for c in chunks]
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg_len = float(self.doc_len.mean()) if len(docs) else 0.0

        # Inverted index: word -> [(chunk position, count in that chunk), ...].
        # A search then only touches chunks that contain a query word.
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings.setdefault(term, []).append((i, tf))

        n = len(docs)
        # The "+1 inside the log" variant (Lucene) keeps IDF positive even for
        # words that appear in more than half of the chunks.
        self.idf = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for term, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for `query` (0 for chunks with no query word)."""
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        if not self.chunks:
            return scores
        # Duplicate query words are counted once.
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, []):
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, k: int, where: dict[str, Any] | None = None) -> list[tuple[int, float]]:
        """Top k as (chunk position, BM25 score), best first. Chunks scoring 0 are never returned."""
        scores = self.scores(query)
        if where:
            allowed = np.array(
                [matches_where({"doc_id": c.doc_id, "category": c.category}, where) for c in self.chunks],
                dtype=bool,
            )
            scores = np.where(allowed, scores, 0.0)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
