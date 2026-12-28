"""Run the evaluation set and write a metrics table.

Usage (from the project root, venv active):
    python eval/run_eval.py --retrieval-only                      # seconds: Recall@k, MRR for 256 and 510
    python eval/run_eval.py --retrieval-only --chunk-sizes 256 --modes dense bm25 hybrid
    python eval/run_eval.py --chunk-sizes 256 --label baseline    # full run incl. LLM + judge (~20 min per chunk size)
    python eval/run_eval.py --limit 5                             # quick smoke test

Outputs (eval/results/):
    <run_id>/summary.json, <run_id>/per_question_<chunk>.jsonl   all details of one run
    summary.csv                                                  one row per run x chunk size x mode, rebuilt from all runs

Metrics:
    Retrieval (answerable questions, page-level): Recall@1/3/5/10, MRR@10
    Answering (pipeline as used in production, top_k from config):
      answered_rate      answerable questions that got an answer (not refused)
      refusal_accuracy   unanswerable questions that were refused
      citation_hit_rate  answered questions citing at least one gold page
      faithfulness       judge: answer supported by the retrieved sources (all answered questions)
      correctness        judge: answer matches reference (answerable; a refusal scores 0)
      latency p50/p95    retrieval and end-to-end, in ms
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.agent import Agent, AgentAnswer  # noqa: E402
from agent.catalog import DocumentNameFilter  # noqa: E402
from config import get_settings  # noqa: E402
from evaluation.judge import Judge  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    first_relevant_rank,
    gold_pages,
    mean,
    mrr,
    percentile,
    recall_at_k,
)
from generation.llm import LLMError, LLMUnavailableError, OllamaClient  # noqa: E402
from rag.factory import build_catalog  # noqa: E402
from rag.pipeline import RagPipeline  # noqa: E402
from retrieval.embedder import Embedder  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retriever import MODES, Retriever, make_retriever  # noqa: E402
from retrieval.vector_store import VectorStore  # noqa: E402

RESULTS_DIR = ROOT / "eval" / "results"
K_VALUES = (1, 3, 5, 10)

logger = logging.getLogger("eval")


def load_questions(path: Path, limit: int | None) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for q in rows:
        if q["answerable"] and not q["sources"]:
            raise ValueError(f"{q['id']}: answerable question without sources")
    return rows[:limit] if limit else rows


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return "unknown"


def evaluate_retrieval(
    questions: list[dict[str, Any]], retriever: Retriever
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Search each answerable question to depth max(K_VALUES); score by gold page."""
    ranks: list[int | None] = []
    per_q: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    for q in questions:
        if not q["answerable"]:
            continue
        t0 = time.perf_counter()
        results = retriever.retrieve(q["question"], k=max(K_VALUES))
        latencies.append((time.perf_counter() - t0) * 1000)
        rank = first_relevant_rank(results, gold_pages(q["sources"]))
        ranks.append(rank)
        per_q[q["id"]] = {
            "first_relevant_rank": rank,
            "retrieved": [f"{r.doc_id} p{r.page} ({r.score:.3f})" for r in results],
        }
    summary = {f"recall@{k}": recall_at_k(ranks, k) for k in K_VALUES}
    summary[f"mrr@{max(K_VALUES)}"] = mrr(ranks)
    summary["retrieval_p50_ms"] = percentile(latencies, 50)
    summary["retrieval_p95_ms"] = percentile(latencies, 95)
    summary["n_answerable"] = len(ranks)
    return summary, per_q


def evaluate_answers(
    questions: list[dict[str, Any]], pipeline: RagPipeline | Agent, judge: Judge | None
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    per_q: dict[str, dict[str, Any]] = {}
    for q in tqdm(questions, desc="answering", unit="q"):
        try:
            out = pipeline.answer(q["question"])
        except LLMUnavailableError:
            raise  # Ollama is down: no point continuing
        except LLMError as e:
            # One bad generation (e.g. Ollama's "token repeat limit") must not end a long run.
            # It counts as a failed answer: not answered, not refused, correctness 0.
            logger.warning("%s: LLM error, counted as a failed answer: %s", q["id"], e)
            per_q[q["id"]] = {"error": str(e), "answer": "", "refused": False, "citations": []}
            if q["answerable"]:
                per_q[q["id"]]["citation_hit"] = False
            continue
        row: dict[str, Any] = {
            "answer": out.answer,
            "refused": out.refused,
            "refusal_reason": out.refusal_reason,
            "citations": [c.label() for c in out.citations],
            "warnings": out.warnings,
            "timings_ms": out.timings_ms,
        }
        if isinstance(out, AgentAnswer):
            row["tool_calls"] = [asdict(r) for r in out.tool_calls]
            row["fallback"] = out.fallback
        if q["answerable"]:
            gold = gold_pages(q["sources"])
            row["citation_hit"] = (
                any((c.doc_id, c.page) in gold for c in out.citations) if not out.refused else None
            )
        if judge and not out.refused:
            # Judge against ALL retrieved sources, numbered exactly as in the generation prompt.
            # (Passing only the cited ones renumbers them, so "[4]" in the answer would point
            # to a source the judge never sees, and correct answers get marked unsupported.)
            row["faithfulness"] = asdict(judge.faithfulness(out.answer, out.sources))
            if q["answerable"]:
                row["correctness"] = asdict(
                    judge.correctness(q["question"], q["reference_answer"], out.answer)
                )
        per_q[q["id"]] = row

    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]
    answered = [q for q in answerable if not per_q[q["id"]]["refused"] and "error" not in per_q[q["id"]]]
    timed = [r for r in per_q.values() if "timings_ms" in r]

    def score(qid: str, key: str) -> float | None:
        v = per_q[qid].get(key)
        return v["score"] if v else None

    summary: dict[str, float] = {
        "answered_rate": len(answered) / len(answerable) if answerable else float("nan"),
        "refusal_accuracy": (
            sum(per_q[q["id"]]["refused"] for q in unanswerable) / len(unanswerable)
            if unanswerable
            else float("nan")
        ),
        "citation_hit_rate": mean(float(per_q[q["id"]]["citation_hit"]) for q in answered),
        "total_p50_ms": percentile([r["timings_ms"]["total"] for r in timed], 50),
        "total_p95_ms": percentile([r["timings_ms"]["total"] for r in timed], 95),
        "llm_errors": sum("error" in r for r in per_q.values()),
    }
    agent_rows = [r for r in per_q.values() if "tool_calls" in r]
    if agent_rows:
        calls = [c for r in agent_rows for c in r["tool_calls"] if not c["automatic"]]
        summary["agent_tool_calls_per_q"] = len(calls) / len(agent_rows)
        summary["agent_invalid_call_rate"] = (
            sum(not c["ok"] for c in calls) / len(calls) if calls else float("nan")
        )
        summary["agent_fallback_rate"] = sum(r["fallback"] is not None for r in agent_rows) / len(agent_rows)
    if judge:
        summary["faithfulness"] = mean(score(qid, "faithfulness") for qid in per_q)
        # A refused answerable question is simply wrong: score it 0, not "missing".
        summary["correctness"] = mean(
            0.0 if per_q[q["id"]]["refused"] or "error" in per_q[q["id"]] else score(q["id"], "correctness")
            for q in answerable
        )
        summary["judge_errors"] = sum(
            1
            for r in per_q.values()
            for key in ("faithfulness", "correctness")
            if key in r and r[key]["label"] is None
        )
    return summary, per_q


def rebuild_history() -> None:
    """Rewrite results/summary.csv from every run's summary.json, oldest first.

    Rebuilding (instead of appending) keeps one header even when runs have
    different columns (retrieval-only vs. full), and deleting a run folder
    removes it from the history.
    """
    rows = [
        row
        for path in sorted(RESULTS_DIR.glob("*/summary.json"))
        for row in json.loads(path.read_text(encoding="utf-8"))
    ]
    for row in rows:  # runs from before M5 had only dense retrieval and one question set
        row.setdefault("retrieval_mode", "dense")
        row.setdefault("question_set", "questions.jsonl")
        row.setdefault("resolve_doc_names", False)  # before M7
        row.setdefault("answerer", "rag")
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with (RESULTS_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.0f}" if v > 10 else f"{v:.3f}"
    return str(v)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers on eval/questions.jsonl")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[256, 510])
    parser.add_argument("--modes", nargs="+", choices=MODES, help="retrieval modes (default RETRIEVAL_MODE)")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM (fast)")
    parser.add_argument("--no-judge", action="store_true", help="generate answers but skip LLM-as-judge")
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    parser.add_argument("--label", default="", help="describes the run, e.g. 'baseline' or 'hybrid'")
    parser.add_argument("--agent", action="store_true", help="answer with the M7 agent instead of plain RAG")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    questions = load_questions(args.questions, args.limit)
    modes = args.modes or [settings.retrieval_mode]

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id,
        "label": args.label,
        "git_commit": git_commit(),
        "question_set": args.questions.name,
        "n_questions": len(questions),
        "embedding_model": settings.embedding_model,
        "llm_model": None if args.retrieval_only else settings.llm_model,
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        "hybrid_candidates": settings.hybrid_candidates,
        "rrf_k": settings.rrf_k,
        "reranker_model": settings.reranker_model if "hybrid_rerank" in modes else None,
        "resolve_doc_names": settings.resolve_doc_names,
        "answerer": "agent" if args.agent else "rag",
    }
    catalog = build_catalog(settings)
    if (settings.resolve_doc_names or args.agent) and catalog is None:
        sys.exit(f"No manifest at {settings.manifest_path}: needed for document names and the agent.")

    embedder = Embedder(
        settings.embedding_model, device=settings.embedding_device, query_prefix=settings.query_prefix
    )
    llm = None
    if not args.retrieval_only:
        llm = OllamaClient(
            settings.ollama_url,
            settings.llm_model,
            temperature=settings.llm_temperature,
            num_ctx=settings.llm_num_ctx,
            timeout=settings.llm_timeout,
        )
    judge = Judge(llm) if llm and not args.no_judge else None
    reranker = (
        CrossEncoderReranker(settings.reranker_model, device=settings.embedding_device)
        if "hybrid_rerank" in modes
        else None
    )

    rows: list[dict[str, Any]] = []
    for chunk_size in args.chunk_sizes:
        store = VectorStore(settings.chroma_dir, f"chunks_{chunk_size}", settings.embedding_model)
        if store.count() == 0:
            sys.exit(f"Collection chunks_{chunk_size} is empty. Run: python scripts/index.py")

        for mode in modes:
            retriever = make_retriever(
                mode,
                embedder,
                store,
                candidates=settings.hybrid_candidates,
                rrf_k=settings.rrf_k,
                reranker=reranker,
            )
            if settings.resolve_doc_names:
                retriever = DocumentNameFilter(retriever, catalog)
            summary, per_q = evaluate_retrieval(questions, retriever)
            if llm:
                pipeline = RagPipeline(retriever, llm, top_k=settings.top_k, min_score=settings.min_score)
                answerer: RagPipeline | Agent = pipeline
                if args.agent:
                    answerer = Agent(pipeline, llm, catalog, max_steps=settings.agent_max_steps)
                try:
                    answer_summary, answer_per_q = evaluate_answers(questions, answerer, judge)
                except LLMError as e:
                    sys.exit(f"LLM error: {e}")
                summary.update(answer_summary)
                for qid, extra in answer_per_q.items():
                    per_q.setdefault(qid, {}).update(extra)

            with (run_dir / f"per_question_{chunk_size}_{mode}.jsonl").open("w", encoding="utf-8") as f:
                for q in questions:
                    f.write(
                        json.dumps(
                            {"id": q["id"], "question": q["question"], **per_q.get(q["id"], {})},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            rows.append({**config, "chunk_size": chunk_size, "retrieval_mode": mode, **summary})

    (run_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    rebuild_history()

    # Markdown table for the terminal / README.
    metric_keys = [k for k in rows[0] if k not in config and k not in ("chunk_size", "retrieval_mode")]
    print(f"\nRun {run_id} {args.label!r} | {len(questions)} questions | commit {config['git_commit']}\n")
    print("| metric | " + " | ".join(f"{r['chunk_size']} {r['retrieval_mode']}" for r in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for k in metric_keys:
        print(f"| {k} | " + " | ".join(fmt(r.get(k)) for r in rows) + " |")
    print(f"\nDetails: {run_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
