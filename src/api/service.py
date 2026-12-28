"""MedDocService: owns the models and state behind the API.

The FastAPI app only translates HTTP <-> these methods, so the app can be
tested with a fake service, and the service is plain Python.

- Models load once (embedder, reranker, BM25 index); the LLM lives in Ollama.
- Chat sessions are kept in memory, least recently used evicted. That is fine
  for one process on one machine; several API workers would need a shared
  store (e.g. Redis) instead.
- One lock serialises model work. On an 8 GB laptop running two requests at
  once only makes both slower (Ollama answers one at a time anyway), and the
  re-index in /ingest must not run while another request is searching.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from agent.agent import Agent, AgentAnswer
from config import Settings
from rag.conversation import Conversation, Turn
from rag.factory import build_agent
from rag.pipeline import RagAnswer, RagPipeline
from retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class MedDocService:
    def __init__(self, settings: Settings, max_sessions: int = 100) -> None:
        self.settings = settings
        self.max_sessions = max_sessions
        self.feedback_path: Path = settings.processed_dir.parent / "feedback.jsonl"
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, Conversation] = OrderedDict()
        self._pipeline: RagPipeline | None = None
        self._agent: Agent | None = None

    # ---------- lifecycle ----------

    def load(self) -> None:
        """Load models (slow, ~10 s). Called at startup so the first request is not slow."""
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        start = time.perf_counter()
        self._agent = build_agent(self.settings)
        self._pipeline = self._agent.pipeline
        logger.info("Models loaded in %.1fs", time.perf_counter() - start)

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def _require(self) -> tuple[RagPipeline, Agent]:
        if self._pipeline is None or self._agent is None:
            self._load_locked()
        assert self._pipeline is not None and self._agent is not None
        return self._pipeline, self._agent

    # ---------- answering ----------

    def query(self, question: str, top_k: int | None, where: dict[str, Any] | None) -> RagAnswer:
        with self._lock:
            pipeline, _ = self._require()
            return pipeline.answer(question, top_k=top_k, where=where)

    def chat(
        self, session_id: str | None, question: str, top_k: int | None, where: dict[str, Any] | None
    ) -> tuple[str, Turn]:
        with self._lock:
            pipeline, _ = self._require()
            session_id, conversation = self._session(session_id, pipeline)
            return session_id, conversation.ask(question, top_k=top_k, where=where)

    def agent(self, question: str) -> AgentAnswer:
        with self._lock:
            _, agent = self._require()
            return agent.answer(question)

    def _session(self, session_id: str | None, pipeline: RagPipeline) -> tuple[str, Conversation]:
        """Existing conversation, or a new one (also when the id is unknown, e.g. after a restart)."""
        if session_id and session_id in self._sessions:
            self._sessions.move_to_end(session_id)
            return session_id, self._sessions[session_id]
        session_id = session_id or uuid.uuid4().hex
        conversation = Conversation(pipeline, max_turns=self.settings.chat_history_turns)
        self._sessions[session_id] = conversation
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)  # least recently used
        return session_id, conversation

    # ---------- ingest, feedback, health ----------

    def ingest(self, chunk_size: int | None = None) -> dict[str, Any]:
        """Re-read the PDFs, re-embed only changed documents, then reload the retriever.

        Reloading matters: the BM25 index is built from the collection at load time.
        """
        from ingest.runner import build_chunks, write_chunks
        from retrieval.embedder import Embedder
        from retrieval.indexer import sync_index

        size = chunk_size or self.settings.chunk_size
        with self._lock:
            start = time.perf_counter()
            result = build_chunks(self.settings, size)
            if not result.chunks:
                raise ValueError(f"No chunks produced. Check {self.settings.raw_dir} and the manifest.")
            write_chunks(result.chunks, self.settings, size)
            store = VectorStore(self.settings.chroma_dir, f"chunks_{size}", self.settings.embedding_model)
            embedder = Embedder(
                self.settings.embedding_model,
                device=self.settings.embedding_device,
                batch_size=self.settings.embedding_batch_size,
                query_prefix=self.settings.query_prefix,
            )
            report = sync_index(result.chunks, store, embedder)
            if size == self.settings.chunk_size:
                self._sessions.clear()  # their sources may no longer exist
                self._load_locked()
            return {
                "documents": result.documents,
                "skipped": result.skipped,
                "chunks": len(result.chunks),
                "embedded": report.chunks_embedded,
                "added": report.added,
                "unchanged": report.skipped,
                "removed": report.removed,
                "collection_size": store.count(),
                "seconds": round(time.perf_counter() - start, 1),
            }

    def feedback(self, record: dict[str, Any]) -> str:
        """Append one rating to data/feedback.jsonl (one JSON object per line)."""
        feedback_id = uuid.uuid4().hex
        row = {"id": feedback_id, "time": datetime.now(timezone.utc).isoformat(), **record}
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.feedback_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return feedback_id

    def health(self) -> dict[str, Any]:
        """Cheap checks only: is Ollama up, is the index filled. No model call."""
        try:
            ollama = httpx.get(f"{self.settings.ollama_url}/api/tags", timeout=2).status_code == 200
        except httpx.HTTPError:
            ollama = False
        try:
            store = VectorStore(
                self.settings.chroma_dir, f"chunks_{self.settings.chunk_size}", self.settings.embedding_model
            )
            chunks = store.count()
        except Exception:  # noqa: BLE001 - health must report, not crash
            logger.exception("Health check: vector store unavailable")
            chunks = 0
        return {
            "status": "ok" if ollama and chunks > 0 else "degraded",
            "ollama": ollama,
            "llm_model": self.settings.llm_model,
            "index_chunks": chunks,
            "retrieval_mode": self.settings.retrieval_mode,
            "models_loaded": self.loaded,
        }

