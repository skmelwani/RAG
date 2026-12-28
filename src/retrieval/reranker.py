"""Cross-encoder reranking: re-order a short list of candidates by reading each
one TOGETHER with the question.

Bi-encoder (bge, used for vector search): question and chunk are embedded
separately, then compared. Fast enough to search every chunk, but the model
never sees the two texts side by side.

Cross-encoder (this file): the question and one chunk go through the model as
a single input, and it outputs one relevance score. Much more precise, but it
must run once per (question, chunk) pair, so it is used only on the ~20-40
candidates that BM25 and vector search already found.

Default model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M parameters, ~90 MB),
trained on MS MARCO search queries. Small enough for CPU and an 8 GB machine.
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from retrieval.vector_store import SearchResult

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def scores(self, query: str, texts: list[str]) -> np.ndarray: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 16) -> None:
        # Imported here so code that never reranks does not pay for the import.
        from sentence_transformers import CrossEncoder

        logger.info("Loading reranker %s on %s", model_name, device)
        self.model_name = model_name
        # max_length 512: the model's limit. Question + a 256-token chunk fits easily;
        # a 510-token chunk is cut at the end, which costs little (the start matters most).
        self.model = CrossEncoder(model_name, device=device, max_length=512)
        _copy_weights_to_aligned_memory(self.model.model)
        self.batch_size = batch_size

    def scores(self, query: str, texts: list[str]) -> np.ndarray:
        """One relevance score per text (higher = more relevant). Not a probability.

        Raises:
            RuntimeError: the model produced NaN/inf. Sorting such scores would give a
                random-looking order without any error, so fail loudly instead.
        """
        if not texts:
            return np.zeros(0, dtype=np.float32)
        s = np.asarray(
            self.model.predict(
                [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
            ),
            dtype=np.float32,
        )
        if not np.isfinite(s).all():
            raise RuntimeError(f"Reranker {self.model_name} returned non-finite scores: {s[:5]}")
        return s


def _copy_weights_to_aligned_memory(model) -> None:  # noqa: ANN001 (a torch.nn.Module)
    """Give every weight its own freshly allocated (aligned) memory.

    The weights are memory-mapped straight from the .safetensors file. In the
    ms-marco-MiniLM file the data starts 2 bytes off a 16-byte boundary, and on
    this setup (torch 2.15, macOS arm64) the fast CPU matrix multiply reads such
    misaligned memory wrongly: every score came out NaN although every weight was
    finite. A copy is aligned. Costs ~90 MB of RAM and a few milliseconds, once.
    """
    for p in model.parameters():
        p.data = p.data.clone()
    for b in model.buffers():
        b.data = b.data.clone()


def rerank(reranker: Reranker, query: str, candidates: list[SearchResult], k: int) -> list[SearchResult]:
    """Return the k candidates the reranker scores highest, best first.

    SearchResult.score keeps the cosine similarity: the refusal threshold is
    tuned on cosine. The reranker only decides the ORDER.
    """
    if not candidates:
        return []
    s = reranker.scores(query, [c.text for c in candidates])
    order = np.argsort(-s, kind="stable")[:k]
    return [candidates[i] for i in order]
