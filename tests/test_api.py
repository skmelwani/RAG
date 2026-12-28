"""Tests for the FastAPI app (fake service) and MedDocService's sessions and feedback (no models)."""

from __future__ import annotations

import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

from agent.agent import AgentAnswer
from agent.tools import ToolCallRecord
from api.app import create_app
from api.service import MedDocService
from config import get_settings
from generation.llm import LLMError, LLMUnavailableError
from rag.conversation import Turn
from rag.pipeline import Citation, RagAnswer
from test_pipeline import THREE, FakeLLM, FakeRetriever


def rag_answer(question: str = "What is an SBOM?") -> RagAnswer:
    return RagAnswer(
        question=question,
        answer="A list of components [1].",
        refused=False,
        citations=[Citation(1, "Cyber Guidance", 10, "doc", "doc-p1-c0")],
        sources=THREE,
        timings_ms={"retrieval": 12.34, "generation": 100.0, "total": 112.34},
    )


class FakeService:
    loaded = True

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple] = []
        self.feedback_rows: list[dict] = []

    def _maybe_fail(self):
        if self.error:
            raise self.error

    def load(self):
        self.calls.append(("load",))

    def query(self, question, top_k, where):
        self._maybe_fail()
        self.calls.append(("query", question, top_k, where))
        return rag_answer(question)

    def chat(self, session_id, question, top_k, where):
        self._maybe_fail()
        self.calls.append(("chat", session_id, question))
        return session_id or "new-session", Turn(question, f"standalone: {question}", rag_answer(question))

    def agent(self, question):
        self._maybe_fail()
        record = ToolCallRecord(1, "get_metadata", {"doc_id": "doc"}, True, 1, 3.0)
        return AgentAnswer(**vars(rag_answer(question)), tool_calls=[record], steps=1)

    def ingest(self, chunk_size=None):
        self._maybe_fail()
        return {
            "documents": ["doc"],
            "skipped": [],
            "chunks": 3,
            "embedded": 0,
            "added": [],
            "unchanged": ["doc"],
            "removed": [],
            "collection_size": 3,
            "seconds": 1.0,
        }

    def feedback(self, record):
        self.feedback_rows.append(record)
        return "fb1"

    def health(self):
        return {
            "status": "ok",
            "ollama": True,
            "llm_model": "m",
            "index_chunks": 3,
            "retrieval_mode": "hybrid_rerank",
            "models_loaded": True,
        }


@pytest.fixture
def service():
    return FakeService()


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:  # `with` runs the startup (lifespan)
        yield c


def test_startup_loads_models(client, service):
    assert ("load",) in service.calls


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_query_returns_answer_citations_and_numbered_sources(client, service):
    r = client.post(
        "/query",
        json={"question": "  What is an SBOM?  ", "top_k": 3, "filters": {"doc_id": ["mdcg_2019_11"]}},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "A list of components [1]."
    assert body["citations"][0] == {
        "number": 1,
        "title": "Cyber Guidance",
        "page": 10,
        "doc_id": "doc",
        "label": "[1] Cyber Guidance, p. 10",
    }
    assert [s["number"] for s in body["sources"]] == [1, 2, 3]
    assert body["timings_ms"]["retrieval"] == 12.3
    assert service.calls[-1] == ("query", "What is an SBOM?", 3, {"doc_id": "mdcg_2019_11"})


def test_query_filters_with_several_values(client, service):
    client.post("/query", json={"question": "q", "filters": {"category": ["a", "b"]}})
    assert service.calls[-1][3] == {"category": {"$in": ["a", "b"]}}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "q", "top_k": 0},
        {"question": "q", "top_k": 99},
        {"question": "x" * 2001},
    ],
)
def test_invalid_query_is_rejected_before_the_service(client, service, payload):
    assert client.post("/query", json=payload).status_code == 422
    assert not [c for c in service.calls if c[0] == "query"]


def test_chat_returns_session_and_rewrite(client, service):
    first = client.post("/chat", json={"question": "What is an SBOM?"}).json()
    assert first["session_id"] == "new-session"
    second = client.post(
        "/chat", json={"question": "Is it mandatory?", "session_id": first["session_id"]}
    ).json()
    assert second["standalone_question"] == "standalone: Is it mandatory?" and second["rewritten"]
    assert service.calls[-1] == ("chat", "new-session", "Is it mandatory?")


def test_agent_returns_tool_calls(client):
    body = client.post("/agent", json={"question": "Is the AI guidance a draft?"}).json()
    assert body["steps"] == 1 and body["fallback"] is None
    assert body["tool_calls"][0]["name"] == "get_metadata" and body["tool_calls"][0]["ok"]


def test_feedback_is_stored(client, service):
    r = client.post(
        "/feedback",
        json={"question": "q", "answer": "a", "rating": "down", "comment": "wrong page", "endpoint": "query"},
    )
    assert r.status_code == 200 and r.json() == {"stored": True, "id": "fb1"}
    assert service.feedback_rows[0]["rating"] == "down"
    assert client.post("/feedback", json={"question": "q", "answer": "a", "rating": 5}).status_code == 422


def test_ingest(client):
    r = client.post("/ingest", json={})
    assert r.status_code == 200 and r.json()["unchanged"] == ["doc"]
    assert client.post("/ingest", json={"chunk_size": 5}).status_code == 422


@pytest.mark.parametrize(
    "error, status",
    [(LLMUnavailableError("Ollama down"), 503), (LLMError("bad model"), 502)],
)
def test_llm_errors_map_to_http_status(error, status):
    with TestClient(create_app(FakeService(error), preload=False)) as c:
        r = c.post("/query", json={"question": "q"})
    assert r.status_code == status and r.json()["detail"] in str(error)


def test_openapi_lists_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/query", "/chat", "/agent", "/ingest", "/health", "/feedback"} <= set(paths)


# ---------- MedDocService (no models: sessions and feedback only) ----------


@pytest.fixture
def real_service(tmp_path):
    settings = dataclasses.replace(get_settings(), processed_dir=tmp_path / "processed", chat_history_turns=2)
    return MedDocService(settings, max_sessions=2)


def test_sessions_are_reused_and_evicted_least_recently_used(real_service):
    from rag.pipeline import RagPipeline

    pipeline = RagPipeline(FakeRetriever(THREE), FakeLLM("Answer [1]."), top_k=3)
    a, conv_a = real_service._session(None, pipeline)
    assert real_service._session(a, pipeline)[1] is conv_a  # same conversation
    b, _ = real_service._session(None, pipeline)
    real_service._session(a, pipeline)  # a is now most recent
    real_service._session(None, pipeline)  # third session evicts b
    assert a in real_service._sessions and b not in real_service._sessions
    assert conv_a.max_turns == 2
    unknown, _ = real_service._session("from-before-restart", pipeline)
    assert unknown == "from-before-restart"


def test_feedback_appends_jsonl(real_service):
    real_service.feedback({"question": "q", "answer": "a", "rating": "up"})
    real_service.feedback({"question": "q2", "answer": "a2", "rating": "down"})
    rows = [json.loads(line) for line in real_service.feedback_path.read_text().splitlines()]
    assert [r["rating"] for r in rows] == ["up", "down"] and all(r["id"] and r["time"] for r in rows)
