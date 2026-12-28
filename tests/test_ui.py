"""Smoke test of the Streamlit UI with the API mocked (Streamlit's AppTest, no server)."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import httpx
from streamlit.testing.v1 import AppTest

UI = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")

HEALTH = {
    "status": "ok",
    "ollama": True,
    "llm_model": "m",
    "index_chunks": 3,
    "retrieval_mode": "hybrid_rerank",
    "models_loaded": True,
}
ANSWER = {
    "question": "Is it mandatory?",
    "answer": "Yes [1].",
    "refused": False,
    "refusal_reason": None,
    "citations": [{"number": 1, "title": "Cyber", "page": 20, "doc_id": "d", "label": "[1] Cyber, p. 20"}],
    "sources": [
        {
            "number": 1,
            "title": "Cyber",
            "page": 20,
            "doc_id": "d",
            "category": "c",
            "score": 0.81,
            "text": "SBOM text",
        }
    ],
    "warnings": [],
    "timings_ms": {"total": 1500.0},
    "session_id": "s1",
    "standalone_question": "Is an SBOM mandatory?",
    "rewritten": True,
}


def fake_api(calls):
    def request(method, url, **kwargs):
        calls.append((method, url, kwargs.get("json")))
        return httpx.Response(200, json=HEALTH if url.endswith("/health") else ANSWER)

    return request


def test_chat_shows_rewrite_answer_and_sources_and_keeps_session():
    calls: list = []
    with mock.patch("httpx.request", side_effect=fake_api(calls)):
        at = AppTest.from_file(UI, default_timeout=30).run()
        at.chat_input[0].set_value("Is it mandatory?").run()
        assert not at.exception
        texts = [m.value for m in at.markdown]
        assert "Yes [1]." in texts and any("[1] Cyber, p. 20" in t for t in texts)
        assert any("Searched for: Is an SBOM mandatory?" in c.value for c in at.caption)
        assert at.session_state.session_id == "s1"
        at.chat_input[0].set_value("And the second?").run()
    chat_calls = [c for c in calls if c[1].endswith("/chat")]
    assert chat_calls[0][2]["session_id"] is None and chat_calls[1][2]["session_id"] == "s1"


def test_api_down_shows_error_not_crash():
    with mock.patch("httpx.request", side_effect=httpx.ConnectError("refused")):
        at = AppTest.from_file(UI, default_timeout=30).run()
    assert not at.exception and any("Cannot reach the API" in e.value for e in at.error)
