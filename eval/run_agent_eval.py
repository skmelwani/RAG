"""Agent-specific checks (M7): does it pick the right tool, and does the answer contain the key fact?

eval/questions_agent.jsonl has questions plain RAG cannot answer well: about the
collection itself (versions, dates, URLs), comparisons across documents, and a
document named in the question. For each question:
    tool_ok    the model itself called one of the expected tools (automatic fallback calls don't count)
    answer_ok  not refused, and every must_contain group matched (case-insensitive)

Usage (from the project root, venv active, Ollama running):
    python eval/run_agent_eval.py
Outputs: eval/results/<run_id>/agent_eval.json and agent_per_question.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from config import get_settings  # noqa: E402
from evaluation.metrics import mean, percentile  # noqa: E402
from rag.factory import build_agent  # noqa: E402
from run_eval import RESULTS_DIR, git_commit  # noqa: E402


def contains_all(answer: str, groups: list[list[str]]) -> bool:
    text = answer.lower()
    return all(any(s.lower() in text for s in group) for group in groups)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the agent's tool use.")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions_agent.jsonl")
    parser.add_argument("--label", default="m7-agent")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    agent = build_agent(settings)
    questions = [json.loads(line) for line in args.questions.open(encoding="utf-8") if line.strip()]

    rows: list[dict[str, Any]] = []
    for q in questions:
        out = agent.answer(q["question"])
        chosen = [r.name for r in out.tool_calls if not r.automatic]
        row = {
            "id": q["id"],
            "kind": q["kind"],
            "question": q["question"],
            "tools_chosen": chosen,
            "tool_ok": any(t in q["expected_tools"] for t in chosen),
            "answer_ok": (not out.refused) and contains_all(out.answer, q["must_contain"]),
            "refused": out.refused,
            "fallback": out.fallback,
            "invalid_calls": sum(not r.ok for r in out.tool_calls),
            "answer": out.answer,
            "citations": [c.label() for c in out.citations],
            "tool_calls": [asdict(r) for r in out.tool_calls],
            "total_ms": out.timings_ms.get("total", 0.0),
        }
        rows.append(row)
        print(
            f"{q['id']} tool_ok={row['tool_ok']!s:5} answer_ok={row['answer_ok']!s:5} "
            f"tools={chosen} {row['total_ms'] / 1000:.1f}s"
        )

    summary = {
        "run_id": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "label": args.label,
        "git_commit": git_commit(),
        "llm_model": settings.llm_model,
        "n": len(rows),
        "tool_accuracy": mean(float(r["tool_ok"]) for r in rows),
        "answer_accuracy": mean(float(r["answer_ok"]) for r in rows),
        "fallback_rate": mean(float(r["fallback"] is not None) for r in rows),
        "invalid_call_rate": (
            sum(r["invalid_calls"] for r in rows) / max(1, sum(len(r["tool_calls"]) for r in rows))
        ),
        "total_p50_ms": percentile([r["total_ms"] for r in rows], 50),
        "total_p95_ms": percentile([r["total_ms"] for r in rows], 95),
    }
    for kind in sorted({r["kind"] for r in rows}):
        subset = [r for r in rows if r["kind"] == kind]
        summary[f"answer_accuracy_{kind}"] = mean(float(r["answer_ok"]) for r in subset)

    out_dir = RESULTS_DIR / summary["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "agent_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "agent_per_question.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps({k: v for k, v in summary.items() if k not in ("run_id", "label", "git_commit")}, indent=2)
    )
    print(f"Details: {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
