"""LLM-as-judge for answer faithfulness and correctness.

Faithfulness: is every claim in the answer supported by the sources it was
given? (Measures hallucination; does not need a reference answer.)
Correctness: does the answer match the reference answer? (Measures usefulness.)

Limitation (say this in the README): the judge is the same small local model
that generates answers. Small judges are lenient and noisy, so treat the
scores as relative (before/after a change), not absolute. A stronger judge
model can be passed in without code changes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Protocol

from generation.llm import LLMError, LLMUnavailableError, Message
from retrieval.vector_store import SearchResult

logger = logging.getLogger(__name__)

FAITHFULNESS_SCORES = {"supported": 1.0, "partly": 0.5, "unsupported": 0.0}
CORRECTNESS_SCORES = {"correct": 1.0, "partly": 0.5, "incorrect": 0.0}

FAITHFULNESS_PROMPT = """You are a strict grader. Decide whether the ANSWER is supported by the SOURCES.
- "supported": every claim in the answer is stated in the sources.
- "partly": some claims are in the sources, some are not.
- "unsupported": the main claims are not in the sources.
Ignore citation markers like [1]. Do not use your own knowledge.
Reply only with JSON: {"verdict": "supported" | "partly" | "unsupported", "reason": "<one sentence>"}"""

CORRECTNESS_PROMPT = """You are a strict grader. Compare the ANSWER to the REFERENCE answer for the QUESTION.
- "correct": the answer contains the key facts of the reference and nothing that contradicts it.
- "partly": the answer contains some key facts but misses important ones.
- "incorrect": the answer misses the key facts or contradicts the reference.
Extra correct detail is fine. Wording does not matter, meaning does.
Reply only with JSON: {"verdict": "correct" | "partly" | "incorrect", "reason": "<one sentence>"}"""


class JsonChatModel(Protocol):
    def chat(self, messages: list[Message], json_mode: bool = False) -> str: ...


@dataclass(frozen=True)
class Verdict:
    label: str | None  # None = the judge reply could not be parsed
    score: float | None
    reason: str


def parse_verdict(raw: str, scores: dict[str, float]) -> Verdict:
    """Parse the judge's JSON. Never raises: a bad reply becomes label=None."""
    try:
        data = json.loads(raw)
        label = str(data.get("verdict", "")).strip().lower()
        reason = str(data.get("reason", ""))
    except (json.JSONDecodeError, AttributeError):
        logger.warning("Judge reply is not JSON: %r", raw[:200])
        return Verdict(None, None, f"unparseable: {raw[:200]}")
    if label not in scores:
        logger.warning("Judge gave unknown verdict %r", label)
        return Verdict(None, None, f"unknown verdict {label!r}: {reason}")
    return Verdict(label, scores[label], reason)


class Judge:
    def __init__(self, llm: JsonChatModel) -> None:
        self.llm = llm

    def faithfulness(self, answer: str, sources: list[SearchResult]) -> Verdict:
        context = "\n\n".join(f"[{i}] {s.text}" for i, s in enumerate(sources, start=1))
        messages: list[Message] = [
            {"role": "system", "content": FAITHFULNESS_PROMPT},
            {"role": "user", "content": f"SOURCES:\n{context}\n\nANSWER:\n{answer}"},
        ]
        return self._ask(messages, FAITHFULNESS_SCORES)

    def correctness(self, question: str, reference: str, answer: str) -> Verdict:
        messages: list[Message] = [
            {"role": "system", "content": CORRECTNESS_PROMPT},
            {
                "role": "user",
                "content": f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nANSWER: {answer}",
            },
        ]
        return self._ask(messages, CORRECTNESS_SCORES)

    def _ask(self, messages: list[Message], scores: dict[str, float]) -> Verdict:
        """One judge call. A failed generation (e.g. Ollama's "token repeat limit") becomes a
        judge error (label None), like an unparseable reply, instead of ending the run."""
        try:
            raw = self.llm.chat(messages, json_mode=True)
        except LLMUnavailableError:
            raise
        except LLMError as e:
            logger.warning("Judge LLM call failed: %s", e)
            return Verdict(None, None, f"judge LLM error: {e}")
        return parse_verdict(raw, scores)
