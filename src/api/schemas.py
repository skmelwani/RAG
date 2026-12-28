"""Request and response schemas: the API's contract, validated by Pydantic.

FastAPI turns these into the OpenAPI docs at /docs, rejects bad input with a
422 before any model runs, and guarantees every response has the same shape.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from rag.pipeline import RagAnswer


class Filters(BaseModel):
    category: list[str] | None = Field(None, description="only these categories, e.g. ['eu_guidance']")
    doc_id: list[str] | None = Field(None, description="only these documents, e.g. ['mdcg_2019_11']")


class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, examples=["What should an SBOM contain?"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


class QueryRequest(Question):
    top_k: int | None = Field(None, ge=1, le=20, description="chunks to retrieve (default TOP_K)")
    filters: Filters | None = None


class ChatRequest(QueryRequest):
    session_id: str | None = Field(
        None, max_length=100, description="omit to start a new conversation; send it back to continue"
    )


class AgentRequest(Question):
    """The agent picks its own filters and number of sources."""


class Citation(BaseModel):
    number: int
    title: str
    page: int
    doc_id: str
    label: str


class Source(BaseModel):
    number: int
    title: str
    page: int
    doc_id: str
    category: str
    score: float = Field(..., description="cosine similarity to the question (1.0 for catalog facts)")
    text: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    refusal_reason: Literal["no_results", "low_score", "llm"] | None
    citations: list[Citation]
    sources: list[Source]
    warnings: list[str]
    timings_ms: dict[str, float]

    @classmethod
    def from_answer(cls, a: RagAnswer, **extra: object) -> AnswerResponse:
        return cls(
            question=a.question,
            answer=a.answer,
            refused=a.refused,
            refusal_reason=a.refusal_reason,
            citations=[
                Citation(number=c.number, title=c.title, page=c.page, doc_id=c.doc_id, label=c.label())
                for c in a.citations
            ],
            sources=[
                Source(
                    number=n,
                    title=s.title,
                    page=s.page,
                    doc_id=s.doc_id,
                    category=s.category,
                    score=round(s.score, 4),
                    text=s.text,
                )
                for n, s in enumerate(a.sources, start=1)
            ],
            warnings=a.warnings,
            timings_ms={k: round(v, 1) for k, v in a.timings_ms.items()},
            **extra,
        )


class ChatResponse(AnswerResponse):
    session_id: str
    standalone_question: str = Field(..., description="what was actually searched")
    rewritten: bool


class ToolCallOut(BaseModel):
    step: int
    name: str
    arguments: dict[str, object]
    ok: bool
    n_sources: int
    ms: float
    error: str | None
    automatic: bool


class AgentResponse(AnswerResponse):
    tool_calls: list[ToolCallOut]
    steps: int
    fallback: str | None


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., max_length=20000)
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=2000)
    endpoint: Literal["query", "chat", "agent"] | None = None
    session_id: str | None = Field(None, max_length=100)


class FeedbackResponse(BaseModel):
    stored: bool
    id: str


class IngestRequest(BaseModel):
    chunk_size: int | None = Field(None, ge=64, le=1024, description="default CHUNK_SIZE")


class IngestResponse(BaseModel):
    documents: list[str]
    skipped: list[str]
    chunks: int
    embedded: int
    added: list[str]
    unchanged: list[str]
    removed: list[str]
    collection_size: int
    seconds: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ollama: bool
    llm_model: str
    index_chunks: int
    retrieval_mode: str
    models_loaded: bool
