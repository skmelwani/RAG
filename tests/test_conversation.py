"""Tests for follow-up rewriting and the chat session (fake retriever and LLM, no Ollama)."""

from __future__ import annotations

import pytest

from generation.llm import LLMUnavailableError
from generation.prompt import REFUSAL
from rag.conversation import (
    CONDENSE_SYSTEM_PROMPT,
    MAX_REWRITE_CHARS,
    Conversation,
    build_condense_messages,
    clean_rewrite,
    condense_question,
)
from rag.pipeline import RagPipeline
from test_pipeline import THREE, FakeRetriever


class RoutingLLM:
    """Answers rewrite prompts and answer prompts differently, and records both."""

    def __init__(self, rewrites: list[str] | None = None, answer: str = "Answer [1].") -> None:
        self.rewrites = list(rewrites or [])
        self.answer = answer
        self.rewrite_calls: list[list[dict]] = []
        self.answer_calls: list[list[dict]] = []

    def chat(self, messages):
        if messages[0]["content"] == CONDENSE_SYSTEM_PROMPT:
            self.rewrite_calls.append(messages)
            return self.rewrites.pop(0)
        self.answer_calls.append(messages)
        return self.answer


def make_chat(rewrites=None, answer="Answer [1].", max_turns=3):
    retriever, llm = FakeRetriever(THREE), RoutingLLM(rewrites, answer)
    pipeline = RagPipeline(retriever, llm, top_k=3, min_score=0.5)
    return Conversation(pipeline, max_turns=max_turns), retriever, llm


# ---------- clean_rewrite ----------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("How does the MDR classify standalone software?", "How does the MDR classify standalone software?"),
        ("Standalone question: What is a PCCP?", "What is a PCCP?"),
        ('"What is a PCCP?"', "What is a PCCP?"),
        ("**What is a PCCP?**", "What is a PCCP?"),
        ("\n\nWhat is a PCCP?\nThis question asks about...", "What is a PCCP?"),  # first line only
        ("What   is\ta PCCP?", "What is a PCCP?"),
    ],
)
def test_clean_rewrite_extracts_the_question(raw, expected):
    assert clean_rewrite(raw) == expected


@pytest.mark.parametrize("raw", ["", "   \n ", "Question:", REFUSAL, "x" * (MAX_REWRITE_CHARS + 1)])
def test_clean_rewrite_rejects_unusable_output(raw):
    assert clean_rewrite(raw) is None


# ---------- condense prompt ----------


def test_condense_messages_contain_history_and_follow_up():
    msgs = build_condense_messages(
        [("What is an SBOM?", "A list of software components [1][2].")], "Is it mandatory?"
    )
    assert msgs[0] == {"role": "system", "content": CONDENSE_SYSTEM_PROMPT}
    user = msgs[1]["content"]
    assert "User: What is an SBOM?" in user
    assert "Assistant: A list of software components." in user  # citations removed
    assert "Follow-up question: Is it mandatory?" in user
    assert user.rstrip().endswith("Standalone question:")


def test_condense_messages_truncate_long_answers():
    user = build_condense_messages([("q", "word " * 500)], "f", max_answer_chars=50)[1]["content"]
    answer_line = next(line for line in user.splitlines() if line.startswith("Assistant:"))
    assert len(answer_line) <= len("Assistant: ") + 50
    assert answer_line.endswith("…")


def test_condense_without_history_does_not_call_the_llm():
    llm = RoutingLLM()
    assert condense_question(llm, [], "  What is an SBOM?  ") == "What is an SBOM?"
    assert llm.rewrite_calls == []


def test_condense_falls_back_to_original_on_bad_output():
    llm = RoutingLLM(rewrites=[""])
    assert condense_question(llm, [("q", "a")], "Is it mandatory?") == "Is it mandatory?"


# ---------- Conversation ----------


def test_first_question_is_not_rewritten():
    chat, retriever, llm = make_chat()
    turn = chat.ask("What is an SBOM?")
    assert not turn.rewritten
    assert llm.rewrite_calls == []
    assert retriever.last_query == "What is an SBOM?"
    assert turn.result.timings_ms["rewrite"] == 0.0


def test_follow_up_is_rewritten_and_the_rewrite_is_searched_and_answered():
    chat, retriever, llm = make_chat(rewrites=["Is an SBOM mandatory for cyber devices?"])
    chat.ask("What is an SBOM?")
    turn = chat.ask("Is it mandatory?")
    assert turn.rewritten
    assert turn.question == "Is it mandatory?"
    assert retriever.last_query == "Is an SBOM mandatory for cyber devices?"
    assert "Question: Is an SBOM mandatory for cyber devices?" in llm.answer_calls[-1][1]["content"]
    assert turn.result.timings_ms["total"] >= turn.result.timings_ms["rewrite"]


def test_history_uses_standalone_questions_so_chains_resolve():
    chat, _, llm = make_chat(rewrites=["Is an SBOM mandatory?", "Which document defines SBOM elements?"])
    chat.ask("What is an SBOM?")
    chat.ask("Is it mandatory?")
    chat.ask("Which document defines its elements?")
    prompt = llm.rewrite_calls[-1][1]["content"]
    assert "User: Is an SBOM mandatory?" in prompt
    assert "User: Is it mandatory?" not in prompt


def test_history_is_bounded_by_max_turns():
    chat, _, llm = make_chat(rewrites=["q2", "q3", "q4"], max_turns=2)
    for q in ["q1", "f2", "f3", "f4"]:
        chat.ask(q)
    assert len(chat.turns) == 2
    prompt = llm.rewrite_calls[-1][1]["content"]
    assert "User: q1" not in prompt and "User: q2" in prompt and "User: q3" in prompt


def test_refused_turns_stay_in_history():
    chat, _, llm = make_chat(rewrites=["q2 standalone"], answer=REFUSAL)
    chat.ask("q1")
    chat.ask("f2")
    assert f"Assistant: {REFUSAL}" in llm.rewrite_calls[0][1]["content"]


def test_reset_forgets_history():
    chat, _, llm = make_chat()
    chat.ask("What is an SBOM?")
    chat.reset()
    turn = chat.ask("Is it mandatory?")
    assert not turn.rewritten and llm.rewrite_calls == []


def test_filters_and_top_k_are_passed_through():
    chat, retriever, _ = make_chat()
    chat.ask("q", top_k=2, where={"doc_id": "doc"})
    assert (retriever.last_k, retriever.last_where) == (2, {"doc_id": "doc"})


def test_failed_turn_is_not_stored():
    class DownLLM:
        def chat(self, messages):
            raise LLMUnavailableError("Ollama is not running")

    pipeline = RagPipeline(FakeRetriever(THREE), DownLLM(), top_k=3, min_score=0.5)
    chat = Conversation(pipeline)
    with pytest.raises(LLMUnavailableError):
        chat.ask("q")
    assert chat.turns == []


def test_invalid_arguments():
    chat, _, _ = make_chat()
    with pytest.raises(ValueError):
        chat.ask("   ")
    with pytest.raises(ValueError):
        Conversation(chat.pipeline, max_turns=0)
