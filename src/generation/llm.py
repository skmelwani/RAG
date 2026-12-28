"""Minimal client for a local Ollama server (REST API, no SDK).

RAG needs one call: send chat messages, get the reply text (chat).
The agent (M7) also needs tool calling: send messages plus tool schemas, get
either text or a list of tool calls (chat_tools).
Writing it with plain HTTP shows exactly what goes over the wire, and it is
easy to replace with a fake in tests.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# {"role": "system" | "user" | "assistant" | "tool", "content": "..."}; assistant
# messages may also carry "tool_calls", so values are not always strings.
Message = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]  # parsed JSON; {} if the model sent none


@dataclass
class AssistantReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    message: Message = field(default_factory=dict)  # as returned, to append to the history


class LLMError(RuntimeError):
    """The LLM call failed (bad model name, server error, unexpected reply)."""


class LLMUnavailableError(LLMError):
    """Ollama could not be reached or did not answer in time."""


class OllamaClient:
    """Sends chat messages to Ollama's /api/chat endpoint and returns the reply."""

    def __init__(
        self,
        url: str,
        model: str,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """
        Args:
            url: base URL, e.g. "http://localhost:11434".
            model: Ollama model tag, e.g. "llama3.2:3b".
            temperature: 0 gives the same answer every run (repeatable evaluation).
            num_ctx: context window in tokens. Ollama's default is small, and longer
                prompts are cut from the START, where the system rules are.
            timeout: seconds to wait. The first call also loads the model into RAM.
            transport: only for tests (httpx.MockTransport), to fake the server.
        """
        self.model = model
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self._url = url.rstrip("/")
        # One Client reuses the TCP connection across calls (faster than httpx.post each time).
        self._client = httpx.Client(base_url=self._url, timeout=timeout, transport=transport)

    def chat(self, messages: list[Message], json_mode: bool = False) -> str:
        """Return the model's reply to `messages`.

        json_mode=True makes Ollama constrain the output to valid JSON
        (used by the evaluation judge, whose verdict code must parse).

        Raises:
            LLMUnavailableError: server not running, unreachable or too slow.
            LLMError: model not pulled, server error, or a reply in an unexpected format.
        """
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if json_mode:
            payload["format"] = "json"
        content: str = self._post(payload).get("content", "")
        return content.strip()

    def chat_tools(self, messages: list[Message], tools: list[dict[str, Any]]) -> AssistantReply:
        """Like chat(), but the model may answer with tool calls instead of text.

        `tools` are JSON schemas in the OpenAI/Ollama format:
        {"type": "function", "function": {"name", "description", "parameters"}}.
        Arguments the model sends as a JSON string are parsed; unparsable ones
        become {"_raw": "..."} so the caller can report the error back to the model.
        """
        message = self._post({"model": self.model, "messages": messages, "tools": tools})
        calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {"_raw": args}
            if not isinstance(args, dict):
                args = {"_raw": str(args)}
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=args))
        return AssistantReply(
            content=(message.get("content") or "").strip(), tool_calls=calls, message=message
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST to /api/chat and return the reply's "message" object."""
        payload = {**payload, "stream": False, "options": self.options}  # one JSON reply, not a stream
        start = time.perf_counter()
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.ConnectError as e:
            raise LLMUnavailableError(
                f"Cannot reach Ollama at {self._url}. Is it running? (start the Ollama app or `ollama serve`)"
            ) from e
        except httpx.TimeoutException as e:
            raise LLMUnavailableError(
                f"Ollama did not answer within {self._client.timeout.read}s (model {self.model})."
            ) from e

        if response.status_code == 404:
            raise LLMError(f"Model {self.model!r} not found in Ollama. Run: ollama pull {self.model}")
        if response.status_code != 200:
            raise LLMError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")

        try:
            data = response.json()
            message: dict[str, Any] = data["message"]
            if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
                raise TypeError("message is not an object with text content")
        except (ValueError, KeyError, TypeError) as e:
            raise LLMError(f"Unexpected reply from Ollama: {response.text[:200]}") from e

        logger.info(
            "LLM %s: %.2fs, prompt %s tokens, answer %s tokens",
            self.model,
            time.perf_counter() - start,
            data.get("prompt_eval_count", "?"),
            data.get("eval_count", "?"),
        )
        # If the prompt hit num_ctx, Ollama truncated it silently. Warn so it never goes unnoticed.
        if data.get("prompt_eval_count", 0) >= self.options["num_ctx"]:
            logger.warning(
                "Prompt filled the whole context window (%d tokens): it was probably truncated",
                self.options["num_ctx"],
            )
        return message

    def close(self) -> None:
        self._client.close()
