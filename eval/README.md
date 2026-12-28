# Evaluation

How well does MedDoc find the right pages, answer from them, and refuse when the documents do not cover the question?

## Run it

```bash
python eval/run_eval.py --retrieval-only          # seconds: Recall@k and MRR only
python eval/run_eval.py --label baseline          # full run: retrieval + answers + judge (~45 min on an 8 GB M2)
python eval/run_eval.py --limit 5                 # smoke test
python eval/run_eval.py --retrieval-only --modes dense bm25 hybrid hybrid_rerank   # compare retrieval modes
python eval/run_eval.py --retrieval-only --questions eval/questions_paraphrased.jsonl
python eval/run_followup_eval.py --modes dense hybrid_rerank   # follow-up rewriting (M6), ~1 min
python eval/run_eval.py --chunk-sizes 256 --agent              # answer with the M7 agent instead of plain RAG
python eval/run_agent_eval.py                                  # agent-only questions: tool choice + key facts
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

[questions_paraphrased.jsonl](questions_paraphrased.jsonl) has 12 more questions (added in M5): the same facts and
gold pages as 12 of the originals, reworded in plain language without the documents' terms. They were written before
any run on them and not changed afterwards. See "M5" below for why they exist.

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

## M5: hybrid search and reranking

Four retrieval modes (`--mode` in `scripts/ask.py`, `scripts/search.py`, and `--modes` here):

| Mode | How it ranks chunks |
|---|---|
| `dense` | Vector search only (M1–M4). Finds meaning, misses exact terms. |
| `bm25` | Keyword search (Okapi BM25, k1 1.5, b 0.75). Finds exact terms, misses paraphrases. |
| `hybrid` | Both lists merged with Reciprocal Rank Fusion: score = sum of 1/(60 + rank). |
| `hybrid_rerank` | The top 20 from each list go to a cross-encoder (ms-marco-MiniLM-L-6-v2), which reads question and chunk together and picks the best 5. **Default.** |

### Retrieval, chunks_256

| Mode | Recall@1 | Recall@5 | MRR@10 | Paraphrased Recall@5 | Paraphrased MRR | Retrieval p50 |
|---|---|---|---|---|---|---|
| dense (M4) | 0.605 | 0.860 | 0.691 | 0.333 | 0.278 | 13 ms |
| bm25 | 0.651 | 0.930 | 0.767 | 0.167 | 0.149 | 11 ms |
| hybrid (RRF) | 0.651 | 0.884 | 0.746 | 0.417 | 0.177 | 13 ms |
| **hybrid_rerank** | **0.791** | **0.930** | **0.836** | **0.417** | 0.250 | 438 ms |

Runs `20261210-001603` (original set, also has chunks_510) and `20261210-001707` (paraphrased).

- **The original questions favour keyword search.** They were drafted while reading the PDFs, so they reuse the
  documents' wording, which is exactly what BM25 rewards. On paraphrased questions BM25 drops to 0.167.
  Choosing a mode on the original set alone would have picked BM25, so both sets are used.
- **RRF on its own disappoints.** It averages two rankings, so when one list is wrong it drags the other down:
  for q033 BM25 ranks the gold page 1st, but dense search misses it and the fused rank is 8.
- **The reranker is the only mode that is good on both sets.** It judges relevance itself instead of averaging,
  so it keeps BM25's exact-term hits and dense search's paraphrase hits. Its biggest gain is Recall@1
  (0.605 to 0.791): the right page moves to the top, not just into the top 5.
- **chunks_510** reaches Recall@5 0.953 with hybrid_rerank, but its MRR is lower (0.762 vs 0.836), it is twice as
  slow to rerank (843 ms), and every chunk costs the LLM twice the prompt. 256 stays the default.
- **Paraphrases are still hard** (best 0.417 with only 12 questions). A larger embedding model is the next lever.

### End-to-end, chunks_256 (run `20261210-001913`)

| Metric | M4 dense | M5 hybrid_rerank |
|---|---|---|
| Recall@5 | 0.860 | **0.930** |
| answered_rate | 0.953 | **1.000** |
| refusal_accuracy | 1.000 | 1.000 |
| citation_hit_rate | 0.780 | 0.791 |
| faithfulness (judge) | 0.854 | 0.814 |
| correctness (judge) | 0.756 | **0.814** |
| total p50 / p95 | 12.4 s / 24.0 s | 8.2 s / 16.0 s |

Question by question:

- **Fixed by better retrieval:** q009 (fuzz testing, previously a made-up definition), q028 (rule 11 class IIa),
  q042 (previously wrongly refused), q024 and q043 now correct and citing the gold page.
- **A new failure: q036.** M4 refused it ("How does MDCG 2019-11 define software?"); M5 still misses the
  page, and this time the model answers with an invented definition. A refusal turned into a hallucination.
  q027 is similar: the gold page is missed and the answer adds "or animals" to the definition.
- **Generation errors with the right page at rank 1:** q034 confuses Rule 6 (transient use) with Rule 7
  (short-term use). Retrieval cannot fix this.
- **Most other verdict changes are judge noise.** q003, q029, q031 and q040 were marked worse, but on reading
  they are correct and supported. Faithfulness going from 0.854 to 0.814 is within that noise.
- **Latency:** the lower total time is mostly from a freshly restarted Mac (no swap), not from M5. Reranking adds
  about 0.4–0.7 s per question; generation is still almost all of the time.

### Refusal threshold

`min_score` (0.55) still applies to cosine similarity: in every mode each result carries its cosine score,
and the reranker only changes the order. On all 62 questions with hybrid_rerank, the lowest best-score of an
answerable question is 0.639, so none is blocked; the off-topic question scores 0.459 and is still refused
before the LLM. The pipeline now gates on the best score among the results, because after reranking
rank 1 is not always the highest cosine.

### A bug worth knowing about

The reranker first returned NaN for every score. Its weights, memory-mapped from safetensors, started 2 bytes
off a 16-byte boundary, and PyTorch's CPU matrix multiply returned garbage on that layout. Copying the
weights after loading fixes it (`_copy_weights_to_aligned_memory` in `src/retrieval/reranker.py`), and
`scores()` now raises if any score is not finite. Without that check, the reranker would have produced a
meaningless order with no error, and the only symptom would have been worse metrics.

## M6: follow-up questions

`scripts/chat.py` keeps a conversation. Before searching, a follow-up such as "When is the enhanced one required?"
is rewritten by the LLM into a standalone question ("When is the Enhanced Documentation Level required?") using the
last 3 turns (`CHAT_HISTORY_TURNS`). Only retrieval needs this: the answer step gets the standalone question and the
sources, as in single-question RAG. Code: `src/rag/conversation.py`.

### The test set

[questions_followup.jsonl](questions_followup.jsonl) has 10 two-turn conversations. The first turn is a question
from `questions.jsonl` with its reference answer (fixed, so runs are comparable). The follow-up only makes sense with
that history, and its gold pages come from another question in `questions.jsonl` that was already checked by hand.
Each follow-up is searched four ways:

| Variant | Query |
|---|---|
| raw | the follow-up as typed |
| concat | previous question + follow-up (the naive approach without an LLM) |
| rewrite | the LLM's standalone rewrite |
| ideal | a hand-written standalone question: the upper bound |

### Results (chunks_256, run `20261228-132513`)

| Variant | dense Recall@5 | dense MRR | hybrid_rerank Recall@5 | hybrid_rerank MRR |
|---|---|---|---|---|
| raw | 0.7 | 0.51 | 0.8 | 0.70 |
| concat | 0.4 | 0.23 | 0.6 | 0.51 |
| **rewrite** | 0.6 | 0.39 | **0.9** | **0.75** |
| ideal | 0.8 | 0.58 | 1.0 | 0.85 |

Rewrite latency: p50 1.8 s, p95 2.9 s (llama3.2:3b), on follow-ups only.

- **With the default retriever, rewriting helps** (0.8 to 0.9) and closes half the gap to the ideal question.
  With 10 conversations each one is worth 0.1, so treat this as a direction, not a precise number.
- **Pasting the previous question in front is worse than doing nothing.** The earlier topic dominates the query
  and pulls in the earlier question's pages.
- **Raw follow-ups already do well** because several still contain the key term ("data drift", "heartbeat").
  A harder set, with more "it" and "that one", would show a bigger gap.
- **The remaining miss is a reasoning step:** "the higher of the two levels" needs the model to know that Enhanced
  is higher than Basic. The 3B model writes "the higher of the two documentation levels" and retrieval misses.

### The rewrite prompt, two versions

The first prompt (run `20261228-132354`) scored slightly higher (hybrid_rerank MRR 0.78, dense Recall@5 0.9), but by
reading the rewrites, it often **copied facts from the previous answer into the question**: "Is software that monitors
vital parameters classified as Class IIa by default?" instead of "How is it classified?". The extra words helped
retrieval, but they change the question, and the answer step then answers the changed question. The current prompt
forbids copying facts and yes/no conversions and has one example (not from the test set). It gives up a little
retrieval for rewrites that keep the user's meaning. One rewrite still invents a detail (f02 mentions an
"FD&C Act section"), which is why `chat.py` always shows what was searched.

### Known limitations

- **Vague first questions are not refused.** "Is it mandatory?" with no history has nothing to rewrite against and
  is answered from whatever ranks highest. A check for unresolved references is a possible future step.
- **q036 is a retrieval problem, not a prompt problem.** "How does MDCG 2019-11 define software?" misses the
  definition page, even when filtered to that document, because the document's name in the query pulls in the cover
  pages. "How is software defined?" ranks the definition page 1st. Turning a document name into a filter and dropping
  it from the query is planned for M7 (agent tools).

## M7: document filters and the agent

### Document names become filters

M6 showed that a document's name in a question hurts retrieval: "How does MDCG 2019-11 define software?" pulls in the
cover pages that repeat the name. Now every search checks the question for document names
([config/document_aliases.json](../config/document_aliases.json): "MDR", "MDCG 2019-11", "FDA AI guidance", ...),
filters to those documents and removes the names from the search words (`RESOLVE_DOC_NAMES`, on by default).

| chunks_256, hybrid_rerank | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| M5 | 0.791 | 0.930 | 0.836 |
| **M7 with document filters** | **0.860** | **1.000** | **0.917** |

Run `20261228-190854`. 9 of 43 questions name a document; none got worse, and q027, q033 and q036 (never found
before) are now found. The paraphrased set is unchanged (its questions name no documents). Caveat: the aliases were
written by the same person who wrote the questions, so new phrasings ("the European regulation") will not be caught.

End-to-end (run `20261228-191418`, plain RAG; recorded commit 95f32f4 because the run started a minute before the M7
code was committed, but it ran the M7 code):

| | M5 | M7 plain RAG |
|---|---|---|
| answered_rate | 1.000 | 1.000 |
| refusal_accuracy | 1.000 | 1.000 |
| citation_hit_rate | 0.791 | **0.860** |
| faithfulness / correctness (judge) | 0.814 / 0.814 | 0.860 / 0.860 |
| total p50 | 8.2 s | 13.7 s (heavy swapping during this run; retrieval itself is 0.65 s) |

### The agent

`scripts/agent.py` / `src/agent/`: the LLM picks tools (`search_documents`, `list_documents`, `get_metadata`,
`compare_documents`), the code runs them (at most `AGENT_MAX_STEPS` rounds, repeated calls refused, every call logged),
and the answer is written from all collected sources by the same grounded prompt as plain RAG.

**First version: worse than plain RAG.** On the 50 questions (run `20261228-193606`) it answered 36/43 (plain RAG 43/43),
citation hit rate 0.611 (0.860), correctness 0.628 (0.860). Reading the tool calls showed why: the 3B model added
`category: "fda_guidance"` to almost every search, EU questions included, which filtered out the document with the
answer; it also called `get_metadata` for content questions ("From which date does the MDR apply?") and
`compare_documents` for single-document questions.

**Fix: the agent adds evidence, it never replaces it.**
- The code searches the user's question first (exactly the plain-RAG search) and shows the results to the model;
  the model's tool calls can only add sources.
- The `category` filter is no longer offered to the model (document names already become filters in code).
- If the model chose only catalog tools, the answer is written from the catalog facts alone (document text mentioned
  an older 2014 guidance and the model reported that date); if that is refused, it is retried with all sources.
- Repeated calls are detected after dropping ignored arguments.

### Results

Agent-only questions ([questions_agent.jsonl](questions_agent.jsonl): versions, dates, URLs, comparisons, a named
document), run `20261228-201257`: right tool 9/10, answer contains the key fact 10/10, invalid calls 5%.
These fixes were tuned while looking at this set, so the 50-question run below is the independent check.

The 50 questions (run `20261228-201829`), chunks_256:

| | plain RAG (M7) | agent, first version | **agent, final** |
|---|---|---|---|
| answered_rate | 1.000 | 0.837 | **1.000** |
| refusal_accuracy | 1.000 | 1.000 | 1.000 |
| citation_hit_rate | 0.860 | 0.611 | 0.814 |
| faithfulness / correctness (judge) | 0.860 / 0.860 | 0.750 / 0.628 | 0.881 / 0.837 |
| total p50 | 13.7 s | 17.1 s | 14.6 s |
| model's own tool calls per question | - | 1.0 | 1.0 |
| invalid tool calls | - | 0% | 25% |

- **On ordinary questions the agent now matches plain RAG within noise** (citations: 3 questions worse, 1 better;
  one question is 2.3 points). It is not better on them: the plain-RAG search already finds the right page for all
  43, so extra tool calls can only add distractors. Its value is the questions plain RAG cannot answer
  (collection metadata, comparisons). **Plain RAG stays the default** for `/query` and `/chat`; the agent is `/agent`.
- **25% of the model's own tool calls are invalid** but harmless: they are caught and reported back, and the initial
  sources remain. The patterns: source numbers passed as a document id (`doc_id: "[1]"`) and `compare_documents`
  with a single document. The model also calls a tool on 49 of 50 questions although it is told to reply DONE when
  the shown results suffice, which costs about 1-5 s per question.
- **Robustness:** Ollama sometimes aborts a generation ("token repeat limit reached", a 3B model looping). The
  evaluation now records that question as a failed answer (or a judge error) instead of ending the run; in this run
  it hit the judge once.

**Lesson:** with a small model, letting the LLM *decide* is risky when its decision can *remove* evidence. Tools that
only add information (and code that guarantees the plain-RAG baseline) make the agent safe to use.

