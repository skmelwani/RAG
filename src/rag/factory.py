"""Build the real components from Settings, so scripts don't repeat the wiring.

Tests don't use this: they pass fakes straight into RagPipeline / Conversation.
"""

from __future__ import annotations

from agent.catalog import DocumentCatalog, DocumentNameFilter
from config import Settings
from generation.llm import OllamaClient
from rag.pipeline import RagPipeline
from retrieval.embedder import Embedder
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import Retriever, make_retriever
from retrieval.vector_store import VectorStore


class EmptyIndexError(RuntimeError):
    """The Chroma collection has no chunks: run scripts/index.py first."""


def build_llm(settings: Settings) -> OllamaClient:
    return OllamaClient(
        settings.ollama_url,
        settings.llm_model,
        temperature=settings.llm_temperature,
        num_ctx=settings.llm_num_ctx,
        timeout=settings.llm_timeout,
    )


def build_catalog(settings: Settings) -> DocumentCatalog | None:
    """Documents from the manifest plus their aliases; None if there is no manifest."""
    if not settings.manifest_path.exists():
        return None
    return DocumentCatalog.load(settings.manifest_path, settings.document_aliases_path)


def build_retriever(settings: Settings, mode: str | None = None) -> Retriever:
    """Retriever over chunks_<CHUNK_SIZE> in `mode` (default RETRIEVAL_MODE).

    With RESOLVE_DOC_NAMES, document names in a query become a filter.

    Raises:
        EmptyIndexError: the collection is empty.
    """
    collection = f"chunks_{settings.chunk_size}"
    store = VectorStore(settings.chroma_dir, collection, settings.embedding_model)
    if store.count() == 0:
        raise EmptyIndexError(f"Collection {collection} is empty. Run: python scripts/index.py")
    embedder = Embedder(
        settings.embedding_model,
        device=settings.embedding_device,
        query_prefix=settings.query_prefix,
    )
    mode = mode or settings.retrieval_mode
    reranker = (
        CrossEncoderReranker(settings.reranker_model, device=settings.embedding_device)
        if mode == "hybrid_rerank"
        else None
    )
    retriever = make_retriever(
        mode,
        embedder,
        store,
        candidates=settings.hybrid_candidates,
        rrf_k=settings.rrf_k,
        reranker=reranker,
    )
    catalog = build_catalog(settings) if settings.resolve_doc_names else None
    return DocumentNameFilter(retriever, catalog) if catalog else retriever


def build_pipeline(settings: Settings, mode: str | None = None) -> RagPipeline:
    return RagPipeline(
        build_retriever(settings, mode),
        build_llm(settings),
        top_k=settings.top_k,
        min_score=settings.min_score,
    )


def build_agent(settings: Settings, mode: str | None = None):  # -> agent.agent.Agent
    """Agent over the default pipeline. Needs the manifest (data/manifest.csv)."""
    from agent.agent import Agent  # local import: agent imports rag.pipeline

    catalog = build_catalog(settings)
    if catalog is None:
        raise FileNotFoundError(
            f"No manifest at {settings.manifest_path}: the agent needs the document list."
        )
    pipeline = build_pipeline(settings, mode)
    return Agent(pipeline, pipeline.llm, catalog, max_steps=settings.agent_max_steps)
