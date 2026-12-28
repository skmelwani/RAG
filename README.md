# MedDoc Assistant

A local retrieval-augmented generation (RAG) system for medical-device regulations. It answers questions from five
public FDA and EU documents (the EU MDR, MDCG 2019-11, and FDA guidance on cybersecurity, AI-enabled devices and device
software). Every answer cites the source page, and the system refuses when the documents don't cover the question.

Everything runs on a laptop: an 8 GB MacBook Air, a 3B-parameter LLM in [Ollama](https://ollama.com) and small
embedding and reranking models on the CPU. No data leaves the machine.

- **Grounded answers with citations.** Answers come only from retrieved text, and each citation maps to a document and page.
- **Hybrid retrieval.** BM25 keyword search and vector search run side by side, and a cross-encoder reranker picks the best chunks.
  Document names in a question ("under the MDR") become filters.
- **Conversation.** Follow-up questions are rewritten into standalone questions before searching.
- **Agent.** The LLM chooses tools (search, document metadata, compare documents) within a step limit, and every
  tool call is logged.
- **API and UI.** A FastAPI service (`/query`, `/chat`, `/agent`, `/ingest`, `/health`, `/feedback`) and a Streamlit chat page
  with expandable sources.
- **Measured.** A hand-checked evaluation set covers retrieval, answers, refusals and latency, and every change was
  re-run against it.

## Architecture

```mermaid
flowchart LR
    PDF[PDFs + manifest] --> ING[Ingest: extract, clean, chunk 256 tokens]
    ING --> EMB[bge-small embeddings] --> DB[(Chroma, HNSW)]
    ING --> BM[BM25 index]
    Q[Question] --> RW{Follow-up?}
    RW -- yes --> CQ[LLM rewrites to standalone question] --> DF
    RW -- no --> DF[Document names to filter]
    DF --> BM & DB
    BM & DB --> RR[Cross-encoder reranks top 20 + 20]
    RR --> GATE{Best cosine >= 0.55?}
    GATE -- no --> REF[Refuse]
    GATE -- yes --> LLM[llama3.2:3b, grounded prompt] --> CIT[Validate citations] --> A[Answer + sources]
```

The agent path replaces the single search with a loop: the LLM picks tools, the code runs them, and the answer is
written from all collected sources by the same grounded prompt.

## Results

Evaluation set: 50 questions (43 answerable, each with a gold page checked by hand; 7 that the documents don't
answer). Plus 12 paraphrased questions, 10 follow-up conversations and 10 agent questions. Details:
[eval/README.md](eval/README.md).

| Milestone | Change | Recall@5 | MRR@10 | Answered | Refused (of 7) | Median latency |
|---|---|---|---|---|---|---|
| M4 | Vector search baseline | 0.860 | 0.691 | 41/43 | 7/7 | 12.4 s |
| M5 | + BM25, RRF, cross-encoder reranker | 0.930 | 0.836 | 43/43 | 7/7 | 8.2 s |
| M7 | + document names become filters | **1.000** | **0.917** | 43/43 | 7/7 | 13.7 s* |

- **Follow-ups (M6):** rewriting raises follow-up Recall@5 from 0.8 to 0.9. Pasting the previous question in front
  makes it worse (0.6).
- **Agent (M7):** on 10 questions plain RAG can't handle (versions, dates, URLs, comparisons) it gives the right
  answer 10/10 and the right tool 9/10. On the 50 standard questions it matches plain RAG within noise
  (43/43 answered, 7/7 refused, correct citations 0.81 vs 0.86). The first version answered only 36/43,
  because the 3B model put wrong filters on its searches. It was redesigned so the model's tool calls can only add evidence.
- *Latency in the M7 run was inflated by memory swapping on the 8 GB laptop. Retrieval itself takes about 0.5 s, and
  nearly all the rest is generation.
- **Judge scores** (faithfulness and correctness, graded by the same 3B model) are approximate. A manual check found the
  judge too strict on word-for-word answers and too lenient on one wrong definition. Retrieval, refusal and
  citation metrics come from deterministic code.

## Quickstart (local)

Requirements: Python 3.11, [Ollama](https://ollama.com), about 4 GB of free RAM.

```bash
git clone https://github.com/skmelwani/RAG.git && cd RAG
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
ollama pull llama3.2:3b

# Download the five PDFs into data/raw/ (links in SOURCES.md), then:
python scripts/ingest.py          # PDFs -> cleaned, chunked JSONL
python scripts/index.py           # embed into Chroma (only changed documents are re-embedded)

python scripts/ask.py "What should an SBOM contain?"
python scripts/chat.py            # conversation with follow-ups
python scripts/agent.py "Is the FDA AI guidance final or a draft?"
```

API and UI:

```bash
uvicorn api.app:build_app --factory --app-dir src --port 8000   # docs at http://localhost:8000/docs
streamlit run ui/app.py                                          # http://localhost:8501
```

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How does MDCG 2019-11 define software?"}' | python -m json.tool
```

## Docker

```bash
docker compose up --build              # Ollama + API + UI; the first start pulls the LLM and models
curl -X POST localhost:8000/ingest     # first time: index the PDFs in ./data/raw
```

On a Mac, Ollama inside Docker cannot use the GPU. Run the Ollama app natively and start only the API and UI:
`OLLAMA_URL=http://host.docker.internal:11434 docker compose up --build --no-deps api ui`.

## Configuration

All settings come from environment variables (or `.env`; see [.env.example](.env.example)). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `llama3.2:3b` | Any Ollama model. A larger model needs more RAM; re-run the evaluation after switching |
| `RETRIEVAL_MODE` | `hybrid_rerank` | `dense`, `bm25`, `hybrid` (RRF) or `hybrid_rerank` |
| `TOP_K` | `5` | Chunks given to the LLM |
| `MIN_SCORE` | `0.55` | Refuse without calling the LLM if the best chunk's cosine similarity is lower |
| `CHUNK_SIZE` | `256` | Tokens per chunk (256 beat 510 in the evaluation) |
| `RESOLVE_DOC_NAMES` | `true` | Document names in a question become a filter ([config/document_aliases.json](config/document_aliases.json)) |
| `CHAT_HISTORY_TURNS` | `3` | Turns used to rewrite follow-up questions |
| `AGENT_MAX_STEPS` | `4` | Tool-calling rounds before the agent must answer |

## Project layout

```
src/
  ingest/       PDF loading, cleaning, token-based chunking, shared ingest runner
  retrieval/    embedder, Chroma store, BM25, RRF, cross-encoder reranker, retrievers
  generation/   Ollama client (chat + tool calls), grounded prompt
  rag/          pipeline (retrieve -> refuse? -> generate -> cite), conversation, factory
  agent/        document catalog and name filter, tools, agent loop
  evaluation/   metrics (Recall@k, MRR, percentiles), LLM judge
  api/          FastAPI app, Pydantic schemas, service (models, sessions, feedback)
ui/             Streamlit chat
scripts/        ingest, index, search, ask, chat, agent
eval/           question sets, evaluation scripts, results per run, findings
tests/          pytest with fakes: no Ollama or GPU needed (runs in CI)
```

## Design decisions

- **Numbered citations, validated in code.** The model cites `[n]`, and code maps each number to a title and page. Citations to
  sources that weren't shown are removed and flagged.
- **Two refusal layers.** A cosine-score gate runs before the LLM (it catches off-topic questions cheaply), and an exact
  refusal sentence from the LLM catches in-domain questions the documents don't answer.
- **Retrieval first.** Most wrong answers in M4 started with a retrieval miss. M5 (hybrid search and reranking) and M7 (document
  filters) took Recall@5 from 0.86 to 1.00.
- **The agent decides, the pipeline answers.** A 3B model is unreliable at tool use, so the loop only chooses what to
  fetch. The answer comes from the same grounded prompt and checks as plain RAG. With no tool call, a default search runs,
  and a tool-calling failure falls back to plain RAG.
- **Everything is injectable.** Components are passed in and typed as protocols, so 200+ tests run in seconds with fakes,
  and the LLM can be swapped through config.

## Limitations and next steps

- **A 3B model** limits answer quality, and its judgements in the evaluation are approximate. Next: try an 8B model
  (`LLM_MODEL`) on a larger machine and compare on the same evaluation set.
- **Paraphrased questions are still hard** (Recall@5 0.42 on 12 questions). A larger embedding model is the next lever.
- **Vague first questions** ("Is it mandatory?" with no history) are answered instead of refused.
- **Chat sessions are kept in memory** in one API process. Several workers would need a shared store.
- **The evaluation set is small** (43 answerable questions; one question is worth about 2.3 points), so small differences
  are weak evidence.

Document sources and licences: [SOURCES.md](SOURCES.md).
