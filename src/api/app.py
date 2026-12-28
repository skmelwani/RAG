"""FastAPI app: HTTP in, MedDocService calls, Pydantic JSON out.

Run (from the project root, venv active, Ollama running):
    uvicorn api.app:build_app --factory --app-dir src --port 8000
Docs: http://localhost:8000/docs

Endpoints are plain `def` (not `async def`): the work is CPU/model bound and
blocking, and FastAPI runs sync endpoints in a thread pool, so the server
stays responsive (e.g. /health) while an answer is being generated.

Errors: invalid input -> 422 (Pydantic), Ollama down -> 503, other LLM
failures -> 502, missing index or manifest -> 503 with a hint.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from agent.agent import AgentAnswer
from api.schemas import (
    AgentRequest,
    AgentResponse,
    AnswerResponse,
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    Filters,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    ToolCallOut,
)
from generation.llm import LLMError, LLMUnavailableError
from rag.conversation import Turn
from rag.factory import EmptyIndexError
from rag.pipeline import RagAnswer
from retrieval.vector_store import make_filter

logger = logging.getLogger(__name__)


class Service(Protocol):
    """What the app needs; MedDocService in production, a fake in tests."""

    loaded: bool

    def load(self) -> None: ...
    def query(self, question: str, top_k: int | None, where: dict[str, Any] | None) -> RagAnswer: ...
    def chat(
        self, session_id: str | None, question: str, top_k: int | None, where: dict[str, Any] | None
    ) -> tuple[str, Turn]: ...
    def agent(self, question: str) -> AgentAnswer: ...
    def ingest(self, chunk_size: int | None = None) -> dict[str, Any]: ...
    def feedback(self, record: dict[str, Any]) -> str: ...
    def health(self) -> dict[str, Any]: ...


def _where(filters: Filters | None) -> dict[str, Any] | None:
    if filters is None:
        return None

    def one_or_many(values: list[str] | None) -> str | list[str] | None:
        if not values:
            return None
        return values[0] if len(values) == 1 else values

    return make_filter(category=one_or_many(filters.category), doc_id=one_or_many(filters.doc_id))


def create_app(service: Service, preload: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if preload:
            try:
                service.load()
            except (EmptyIndexError, FileNotFoundError) as e:
                # Start anyway: /health reports it and /ingest can fix it.
                logger.error("Models not loaded at startup: %s", e)
        yield

    app = FastAPI(
        title="MedDoc Assistant API",
        version="1.0.0",
        description="Grounded answers with citations over medical-device regulations (local RAG).",
        lifespan=lifespan,
    )

    @app.exception_handler(LLMUnavailableError)
    def llm_unavailable(_: Request, e: LLMUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(e)})

    @app.exception_handler(LLMError)
    def llm_error(_: Request, e: LLMError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(e)})

    @app.exception_handler(EmptyIndexError)
    def empty_index(_: Request, e: EmptyIndexError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": f"{e} (or POST /ingest)"})

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, Any]:
        return service.health()

    @app.post("/query", response_model=AnswerResponse, tags=["answer"])
    def query(req: QueryRequest) -> AnswerResponse:
        """One question, one grounded answer with citations (no memory)."""
        return AnswerResponse.from_answer(service.query(req.question, req.top_k, _where(req.filters)))

    @app.post("/chat", response_model=ChatResponse, tags=["answer"])
    def chat(req: ChatRequest) -> ChatResponse:
        """Conversation: follow-ups are rewritten into standalone questions. Send session_id back."""
        session_id, turn = service.chat(req.session_id, req.question, req.top_k, _where(req.filters))
        return ChatResponse.from_answer(
            turn.result,
            session_id=session_id,
            standalone_question=turn.standalone,
            rewritten=turn.rewritten,
        )

    @app.post("/agent", response_model=AgentResponse, tags=["answer"])
    def agent(req: AgentRequest) -> AgentResponse:
        """The LLM chooses tools (search, list/metadata, compare); every tool call is returned."""
        out = service.agent(req.question)
        return AgentResponse.from_answer(
            out,
            tool_calls=[ToolCallOut(**vars(r)) for r in out.tool_calls],
            steps=out.steps,
            fallback=out.fallback,
        )

    @app.post("/ingest", response_model=IngestResponse, tags=["system"])
    def ingest(req: IngestRequest | None = None) -> dict[str, Any]:
        """Re-read the PDFs in the manifest; only changed documents are re-embedded. Takes minutes."""
        try:
            return service.ingest((req or IngestRequest()).chunk_size)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/feedback", response_model=FeedbackResponse, tags=["system"])
    def feedback(req: FeedbackRequest) -> FeedbackResponse:
        """Thumbs up/down on an answer, stored in data/feedback.jsonl for later review."""
        return FeedbackResponse(stored=True, id=service.feedback(req.model_dump()))

    return app


def build_app() -> FastAPI:
    """The production app (uvicorn --factory calls this; importing this module has no side effects)."""
    from api.service import MedDocService
    from config import get_settings

    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app(MedDocService(settings), preload=os.getenv("API_PRELOAD", "true").lower() == "true")
