"""Ask the agent: the LLM chooses tools (search, list/metadata, compare), then answers with citations.

Usage (from the project root, venv active, Ollama running, after scripts/index.py):
    python scripts/agent.py "Which documents do you have?"
    python scripts/agent.py "Is the FDA AI guidance final or a draft?"
    python scripts/agent.py "How do the MDR and the FDA cybersecurity guidance treat software updates?"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import get_settings  # noqa: E402
from generation.llm import LLMError  # noqa: E402
from rag.factory import EmptyIndexError, build_agent  # noqa: E402
from retrieval.retriever import MODES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the MedDoc agent a question.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=MODES, help="retrieval mode (default RETRIEVAL_MODE)")
    parser.add_argument("--verbose", action="store_true", help="log every tool call as it happens")
    args = parser.parse_args()

    level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("agent").setLevel(level)
    settings = get_settings()
    try:
        agent = build_agent(settings, args.mode)
        out = agent.answer(args.question)
    except (EmptyIndexError, FileNotFoundError) as e:
        sys.exit(str(e))
    except LLMError as e:
        sys.exit(f"LLM error: {e}")

    print("\nTool calls:")
    for r in out.tool_calls:
        flag = " (automatic)" if r.automatic else ""
        status = "ok" if r.ok else f"ERROR: {r.error}"
        print(
            f"  {r.step}. {r.name}{flag} {json.dumps(r.arguments, ensure_ascii=False)} -> "
            f"{r.n_sources} sources, {r.ms:.0f} ms, {status}"
        )
    if out.fallback:
        print(f"  (fallback: {out.fallback})")

    print(f"\nQ: {out.question}\n")
    print(textwrap.fill(out.answer, 100))
    if out.refused:
        print(f"\n(refused: {out.refusal_reason})")
    if out.citations:
        print("\nSources:")
        for c in out.citations:
            print(f"  {c.label()}")
    for w in out.warnings:
        print(f"\nWarning: {w}")
    t = out.timings_ms
    print(
        f"\nTiming: tools {t.get('agent', 0):.0f} ms | generation {t.get('generation', 0):.0f} ms | "
        f"total {t.get('total', 0):.0f} ms"
    )


if __name__ == "__main__":
    main()
