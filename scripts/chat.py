"""Chat with the documents: follow-up questions are rewritten using the conversation.

Usage (from the project root, venv active, Ollama running, after scripts/index.py):
    python scripts/chat.py
    python scripts/chat.py --mode dense --turns 2

Commands inside the chat:
    /sources   show every chunk retrieved for the last answer
    /reset     forget the conversation
    /quit      exit (or Ctrl-D)
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import get_settings  # noqa: E402
from generation.llm import LLMError  # noqa: E402
from rag.conversation import Conversation, Turn  # noqa: E402
from rag.factory import EmptyIndexError, build_pipeline  # noqa: E402
from retrieval.retriever import MODES  # noqa: E402


def print_turn(turn: Turn) -> None:
    if turn.rewritten:
        print(f"  (searched for: {turn.standalone})")
    result = turn.result
    print()
    print(textwrap.fill(result.answer, 100))
    if result.refused:
        print(f"  (refused: {result.refusal_reason})")
    for c in result.citations:
        print(f"  {c.label()}")
    for w in result.warnings:
        print(f"  Warning: {w}")
    t = result.timings_ms
    print(
        f"  [rewrite {t.get('rewrite', 0):.0f} ms | retrieval {t.get('retrieval', 0):.0f} ms | "
        f"generation {t.get('generation', 0):.0f} ms]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the indexed documents.")
    parser.add_argument("--mode", choices=MODES, help="retrieval mode (default RETRIEVAL_MODE)")
    parser.add_argument("--turns", type=int, help="history turns for rewriting (default CHAT_HISTORY_TURNS)")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    print("Loading models...")
    try:
        pipeline = build_pipeline(settings, args.mode)
    except EmptyIndexError as e:
        sys.exit(str(e))
    chat = Conversation(pipeline, max_turns=args.turns or settings.chat_history_turns)
    print("Ask a question. Commands: /sources, /reset, /quit\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in ("/quit", "/exit"):
            break
        if question == "/reset":
            chat.reset()
            print("  (conversation cleared)\n")
            continue
        if question == "/sources":
            if not chat.turns:
                print("  (no answer yet)\n")
            for n, r in enumerate(chat.turns[-1].result.sources if chat.turns else [], start=1):
                print(f"  [{n}] cosine {r.score:.3f} | {r.title[:60]} | p.{r.page}")
            print()
            continue
        try:
            print_turn(chat.ask(question))
        except LLMError as e:
            print(f"  LLM error: {e}")
        print()


if __name__ == "__main__":
    main()
