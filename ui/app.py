"""Streamlit chat for MedDoc: answers with citations, expandable sources, feedback.

The UI only talks to the API over HTTP (no model code here), so it can run on
another machine or container.

Run (API already running on port 8000):
    streamlit run ui/app.py
    API_URL=http://api:8000 streamlit run ui/app.py   # e.g. in docker-compose
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = float(os.getenv("API_TIMEOUT", "300"))  # the agent on a laptop can take a minute

MODES = {
    "Chat (follow-ups)": "chat",
    "Single question": "query",
    "Agent (tools)": "agent",
}

st.set_page_config(page_title="MedDoc Assistant", page_icon="📄", layout="wide")


def api(method: str, path: str, **kwargs: Any) -> dict[str, Any] | None:
    """Call the API; show a readable error instead of a stack trace."""
    try:
        r = httpx.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except httpx.HTTPError as e:
        st.error(f"Cannot reach the API at {API_URL}: {e}")
        return None
    if r.status_code != 200:
        detail = (
            r.json().get("detail", r.text)
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text
        )
        st.error(f"API error {r.status_code}: {detail}")
        return None
    return r.json()


def show_answer(msg: dict[str, Any], index: int) -> None:
    data = msg["data"]
    if data.get("rewritten"):
        st.caption(f"Searched for: {data['standalone_question']}")
    st.markdown(data["answer"])
    if data["refused"]:
        st.caption(f"Refused ({data['refusal_reason']}): the documents do not seem to cover this.")
    if data["citations"]:
        st.markdown("**Sources:** " + " · ".join(c["label"] for c in data["citations"]))
    for w in data["warnings"]:
        st.warning(w)

    cited = {c["number"] for c in data["citations"]}
    with st.expander(f"All retrieved sources ({len(data['sources'])})"):
        for s in data["sources"]:
            mark = "✅ cited" if s["number"] in cited else ""
            page = f", p. {s['page']}" if s["page"] else ""
            st.markdown(f"**[{s['number']}] {s['title']}{page}** · cosine {s['score']:.3f} {mark}")
            st.text(s["text"])
    if data.get("tool_calls") is not None:
        with st.expander(f"Tool calls ({len(data['tool_calls'])})"):
            for t in data["tool_calls"]:
                status = "ok" if t["ok"] else f"error: {t['error']}"
                auto = " (automatic)" if t["automatic"] else ""
                st.code(
                    f"{t['step']}. {t['name']}{auto} {t['arguments']} -> {t['n_sources']} sources, "
                    f"{t['ms']:.0f} ms, {status}",
                    language=None,
                )
            if data.get("fallback"):
                st.caption(f"Fallback used: {data['fallback']}")
    t = data["timings_ms"]
    st.caption(" | ".join(f"{k} {v / 1000:.1f}s" for k, v in t.items()))

    if msg.get("feedback"):
        st.caption(f"Feedback sent: {msg['feedback']}")
        return
    up, down, _ = st.columns([1, 1, 10])
    for col, rating, icon in ((up, "up", "👍"), (down, "down", "👎")):
        if col.button(icon, key=f"{rating}-{index}"):
            sent = api(
                "POST",
                "/feedback",
                json={
                    "question": data["question"],
                    "answer": data["answer"],
                    "rating": rating,
                    "endpoint": msg["endpoint"],
                    "session_id": st.session_state.get("session_id"),
                },
            )
            if sent:
                msg["feedback"] = rating
                st.rerun()


# ---------- sidebar ----------

with st.sidebar:
    st.title("MedDoc Assistant")
    st.caption("Answers only from the indexed regulatory documents, with citations.")
    mode_label = st.radio("Mode", list(MODES), help="Chat remembers the conversation; the agent picks tools.")
    endpoint = MODES[mode_label]
    top_k = st.slider("Sources per answer", 1, 10, 5, disabled=endpoint == "agent")
    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()
    health = api("GET", "/health")
    if health:
        icon = "🟢" if health["status"] == "ok" else "🟠"
        st.caption(
            f"{icon} API {health['status']} · Ollama {'up' if health['ollama'] else 'down'} · "
            f"{health['llm_model']} · {health['index_chunks']} chunks · {health['retrieval_mode']}"
        )

st.session_state.setdefault("messages", [])
st.session_state.setdefault("session_id", None)

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            show_answer(msg, i)

question = st.chat_input("Ask about SBOMs, MDR classification, AI device guidance...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    payload: dict[str, Any] = {"question": question}
    if endpoint != "agent":
        payload["top_k"] = top_k
    if endpoint == "chat":
        payload["session_id"] = st.session_state.session_id
    with st.chat_message("assistant"), st.spinner("Searching the documents and writing an answer..."):
        data = api("POST", f"/{endpoint}", json=payload)
    if data:
        if endpoint == "chat":
            st.session_state.session_id = data["session_id"]
        st.session_state.messages.append({"role": "assistant", "data": data, "endpoint": endpoint})
        st.rerun()
