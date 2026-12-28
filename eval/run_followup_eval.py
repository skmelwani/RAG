"""Does rewriting follow-up questions help retrieval? (M6)

Each conversation in eval/questions_followup.jsonl has one earlier turn (a
question from questions.jsonl with its reference answer) and a follow-up that
only makes sense with that history. The follow-up is searched four ways:

    raw       the follow-up as typed ("Is it mandatory for cyber devices?")
    concat    previous question + follow-up, the naive no-LLM approach
    rewrite   the LLM's standalone rewrite (what scripts/chat.py does)
    ideal     a hand-written standalone question: the upper bound for rewriting

Usage (from the project root, venv active, Ollama running):
    python eval/run_followup_eval.py
    python eval/run_followup_eval.py --modes dense hybrid_rerank
    python eval/run_followup_eval.py --no-llm          # raw / concat / ideal only, no Ollama

Outputs: eval/results/<run_id>/followup.json (metrics) and followup_per_conversation.jsonl.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from config import get_settings  # noqa: E402
from evaluation.metrics import first_relevant_rank, gold_pages, mrr, percentile, recall_at_k  # noqa: E402
from rag.conversation import condense_question  # noqa: E402
from rag.factory import build_llm, build_retriever  # noqa: E402
from retrieval.retriever import MODES  # noqa: E402
from run_eval import RESULTS_DIR, fmt, git_commit  # noqa: E402

VARIANTS = ("raw", "concat", "rewrite", "ideal")
K_VALUES = (1, 3, 5, 10)


def load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def queries_for(conv: dict[str, Any], rewrite: str | None) -> dict[str, str]:
    history = conv["history"]
    queries = {
        "raw": conv["follow_up"],
        "concat": f"{history[-1]['question']} {conv['follow_up']}",
        "ideal": conv["standalone"],
    }
    if rewrite is not None:
        queries["rewrite"] = rewrite
    return queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate follow-up question rewriting.")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions_followup.jsonl")
    parser.add_argument("--modes", nargs="+", choices=MODES, help="retrieval modes (default RETRIEVAL_MODE)")
    parser.add_argument("--no-llm", action="store_true", help="skip the LLM rewrite")
    parser.add_argument("--label", default="m6-followup")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    convs = load(args.questions)
    modes = args.modes or [settings.retrieval_mode]

    # 1. Rewrite each follow-up once (independent of the retrieval mode).
    rewrites: dict[str, str] = {}
    rewrite_ms: list[float] = []
    if not args.no_llm:
        llm = build_llm(settings)
        for conv in convs:
            history = [(t["question"], t["answer"]) for t in conv["history"]]
            t0 = time.perf_counter()
            rewrites[conv["id"]] = condense_question(llm, history, conv["follow_up"])
            rewrite_ms.append((time.perf_counter() - t0) * 1000)
            print(f"{conv['id']}: {conv['follow_up']}\n   -> {rewrites[conv['id']]}")
        llm.close()

    # 2. Search every variant in every mode and score by gold page.
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary: list[dict[str, Any]] = []
    per_conv: list[dict[str, Any]] = []
    variants = [v for v in VARIANTS if v != "rewrite" or not args.no_llm]
    for mode in modes:
        retriever = build_retriever(settings, mode)
        ranks: dict[str, list[int | None]] = {v: [] for v in variants}
        for conv in convs:
            gold = gold_pages(conv["sources"])
            row: dict[str, Any] = {"id": conv["id"], "mode": mode, "follow_up": conv["follow_up"]}
            for variant, query in queries_for(conv, rewrites.get(conv["id"])).items():
                results = retriever.retrieve(query, k=max(K_VALUES))
                rank = first_relevant_rank(results, gold)
                ranks[variant].append(rank)
                row[variant] = {"query": query, "first_relevant_rank": rank}
            per_conv.append(row)
        for variant in variants:
            entry = {
                "run_id": run_id,
                "label": args.label,
                "git_commit": git_commit(),
                "chunk_size": settings.chunk_size,
                "retrieval_mode": mode,
                "variant": variant,
                "n": len(convs),
            }
            entry.update({f"recall@{k}": recall_at_k(ranks[variant], k) for k in K_VALUES})
            entry["mrr@10"] = mrr(ranks[variant])
            summary.append(entry)
    if rewrite_ms:
        for entry in summary:
            entry["llm_model"] = settings.llm_model
            entry["rewrite_p50_ms"] = percentile(rewrite_ms, 50)
            entry["rewrite_p95_ms"] = percentile(rewrite_ms, 95)

    out = RESULTS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "followup.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "followup_per_conversation.jsonl").open("w", encoding="utf-8") as f:
        for row in per_conv:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 3. Table: one column per mode x variant.
    metrics = [f"recall@{k}" for k in K_VALUES] + ["mrr@10"]
    cols = [(e["retrieval_mode"], e["variant"]) for e in summary]
    print(f"\nRun {run_id} '{args.label}' | {len(convs)} conversations | chunks_{settings.chunk_size}")
    print("| metric | " + " | ".join(f"{m} {v}" for m, v in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for metric in metrics:
        print(f"| {metric} | " + " | ".join(fmt(e[metric]) for e in summary) + " |")
    if rewrite_ms:
        print(
            f"rewrite latency p50 {percentile(rewrite_ms, 50):.0f} ms, p95 {percentile(rewrite_ms, 95):.0f} ms"
        )
    print(f"Details: {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
