# Evaluation

How well does MedDoc find the right pages, answer from them, and refuse when the documents do not cover the question?

## Run it

```bash
python eval/run_eval.py --retrieval-only          # seconds: Recall@k and MRR only
python eval/run_eval.py --label baseline          # full run: retrieval + answers + judge (~45 min on an 8 GB M2)
python eval/run_eval.py --limit 5                 # smoke test
```

Ollama must be running. Each run writes `results/<run_id>/` (summary and every answer, per chunk size)
and rebuilds `results/summary.csv`, one row per run and chunk size.

On an 8 GB machine, close other apps and keep the Mac on power and awake (`caffeinate`).
Under memory pressure a question takes minutes instead of about 25 s.

## The question set

[questions.jsonl](questions.jsonl) has 50 questions, each checked by hand against the PDF page it cites:

- **43 answerable.** Each has gold pages (`doc_id` + page numbers) and a reference answer.
  Types: definitions, facts, procedures, classification, one multi-document question.
- **7 unanswerable.** Six are in-domain but not covered (e.g. EU AI Act fines, GDPR), so they need the LLM to refuse.
  One is off-topic (capital of France), which the score threshold should catch.

## Metrics

| Metric | What it measures |
|---|---|
| Recall@k | Answerable questions with a gold page in the top k results. **Recall@5 matters most: the LLM sees 5 chunks.** |
| MRR@10 | Mean of 1/rank of the first gold page (0 if not in the top 10). Rewards ranking it high. |
| answered_rate | Answerable questions that got an answer (not a refusal). |
| refusal_accuracy | Unanswerable questions that were refused. |
| citation_hit_rate | Answered questions citing at least one gold page. |
| faithfulness | Judge: is the answer supported by the retrieved sources? (catches hallucination) |
| correctness | Judge: does the answer match the reference? A wrong refusal scores 0. |
| p50 / p95 latency | Median and slowest-5% end-to-end time. |

Relevance is scored by **page**, not chunk id, so 256- and 510-token chunks are compared on the same gold labels.

## Baseline results

Run `20261209-210856`: llama3.2:3b, bge-small-en-v1.5, top_k 5, min_score 0.55.

| Metric | chunks_256 | chunks_510 |
|---|---|---|
| Recall@1 | 0.605 | 0.558 |
| Recall@3 | 0.744 | 0.698 |
| **Recall@5** | **0.860** | 0.791 |
| Recall@10 | 0.860 | 0.907 |
| MRR@10 | **0.691** | 0.651 |
| answered_rate | **0.953** (41/43) | 0.930 |
| refusal_accuracy | **1.000** (7/7) | 1.000 |
| citation_hit_rate | **0.780** | 0.700 |
| faithfulness (judge) | 0.854 | 0.825 |
| correctness (judge) | 0.756 | 0.721 |
| retrieval p50 | 18 ms | 25 ms |
| total p50 / p95 | 12.4 s / 24.0 s | 14.0 s / 23.4 s |

**256-token chunks are the default.** They rank the right page higher. 510 only catches up at k=10,
which the LLM never sees.

## Findings

- **Refusal works.** All 7 unanswerable questions were refused: 6 by the LLM, the off-topic one by the
  score threshold before the LLM was called.
- **Retrieval is the main bottleneck.** In 6 of 43 questions the gold page is not in the top 5
  (q009, q024, q028, q033, q036, q042). Two of them were then wrongly refused (q036, q042), and two produced
  poor answers (q009, q028). This is the target for M5 (hybrid search, reranking).
- **Wrong answers happen even with the right page.** q020 invented the term "Simplified Documentation Level",
  and q038 garbled sub-rule 11b.
- **No citations:** one answer (q029) cites nothing, so it cannot be verified.
- **Latency is above the 10 s target** (median 12.4 s). Retrieval takes 18 ms; nearly all the time is generation.

## How far to trust the judge

The judge is the same 3B model that writes the answers, asked for a JSON verdict.

- A bug in an earlier run gave the judge only the cited sources, renumbered, so "[4]" in an answer pointed
  to nothing. That produced 16 false "unsupported" verdicts. Fixed: the judge sees all sources, numbered as in the prompt.
- **Manual check of the 6 "unsupported" verdicts (chunks_256):** 4 were real problems (q020, q028, q038, partly q013)
  and 2 were false alarms (q039 is almost word for word from p.22; q040 is a fair inference from p.28).
  The 35 "supported" verdicts were not fully audited, but they include at least one miss:
  q009 gives a wrong definition of fuzz testing and was still marked "supported".
- Correctness also has wrong verdicts: q041 was marked incorrect although the answer is right, and q024
  "because the wording is not identical", which the grading prompt explicitly says does not matter.

**So:** retrieval, refusal, citation and latency numbers come from deterministic code and are reliable.
The judge scores are approximate: use them to compare runs (before/after a change), not as absolute quality.
A stronger judge (e.g. a 7B model in a separate pass) is the upgrade path if absolute scores are needed.
