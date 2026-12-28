"""Tests for the document catalog, the agent's tools and the agent loop (fakes only, no Ollama)."""

from __future__ import annotations

import json

import httpx
import pytest

from agent.agent import Agent, system_prompt
from agent.catalog import DocumentCatalog, DocumentInfo, DocumentNameFilter, doc_filter
from agent.tools import SourceBook, ToolBox
from generation.llm import AssistantReply, LLMError, LLMUnavailableError, OllamaClient, ToolCall
from generation.prompt import REFUSAL
from rag.pipeline import RagPipeline
from retrieval.vector_store import SearchResult

DOCS = [
    DocumentInfo(
        "eu_mdr",
        "Regulation (EU) 2017/745 (EU MDR)",
        "eu_regulation",
        "OJ L 117",
        aliases=("EU MDR", "MDR", "2017/745"),
    ),
    DocumentInfo("mdcg", "MDCG 2019-11 software guidance", "eu_guidance", "Rev.1", aliases=("MDCG 2019-11",)),
    DocumentInfo(
        "fda_ai",
        "FDA AI-enabled device software",
        "fda_guidance",
        "Draft, January 7, 2025",
        aliases=("FDA AI guidance",),
    ),
]


def chunk(doc_id: str, page: int, score: float = 0.8, n: int = 0) -> SearchResult:
    return SearchResult(
        f"{doc_id}-p{page}-c{n}",
        f"Text of {doc_id} page {page}.",
        doc_id,
        f"Title {doc_id}",
        "cat",
        page,
        score,
    )


class RecordingRetriever:
    """Returns one chunk per call from the filtered document (or 'eu_mdr'), and records calls."""

    def __init__(self, score: float = 0.8) -> None:
        self.calls: list[tuple[str, int, dict | None]] = []
        self.score = score

    def retrieve(self, query, k, where=None):
        self.calls.append((query, k, where))
        doc = "eu_mdr"
        if where and isinstance(where.get("doc_id"), str):
            doc = where["doc_id"]
        return [chunk(doc, len(self.calls), self.score, n) for n in range(min(k, 2))]


class ScriptedLLM:
    """chat_tools replies from a script (one list of ToolCalls per step); chat gives the answer."""

    def __init__(
        self,
        steps: list[list[ToolCall]] | None = None,
        answer: str = "Answer [1].",
        error: Exception | None = None,
    ) -> None:
        self.steps = list(steps or [])
        self.answer = answer
        self.error = error
        self.tool_messages: list[list[dict]] = []

    def chat_tools(self, messages, tools):
        if self.error:
            raise self.error
        self.tool_messages.append(list(messages))
        calls = self.steps.pop(0) if self.steps else []
        return AssistantReply(
            content="" if calls else "DONE",
            tool_calls=calls,
            message={"role": "assistant", "content": "", "tool_calls": []},
        )

    def chat(self, messages):
        return self.answer


@pytest.fixture
def catalog():
    return DocumentCatalog(DOCS)


def make_agent(catalog, steps=None, answer="Answer [1].", error=None, score=0.8, max_steps=4):
    retriever = RecordingRetriever(score)
    llm = ScriptedLLM(steps, answer, error)
    pipeline = RagPipeline(retriever, llm, top_k=5, min_score=0.5)
    return Agent(pipeline, llm, catalog, max_steps=max_steps), retriever, llm


# ---------- catalog ----------


@pytest.mark.parametrize(
    "query, ids, rest",
    [
        ("How does MDCG 2019-11 define software?", ["mdcg"], "How does define software?"),
        (
            "What counts as a serious incident under the MDR?",
            ["eu_mdr"],
            "What counts as a serious incident?",
        ),
        ("How does the EU MDR define a device?", ["eu_mdr"], "How does define a device?"),  # one doc, not two
        ("Class under the MDR, and how does MDCG 2019-11 show it?", ["mdcg", "eu_mdr"], None),
        ("What is an SBOM?", [], "What is an SBOM?"),
        ("Is the FDA AI guidance a draft?", ["fda_ai"], "Is a draft?"),
        ("The MDR?", ["eu_mdr"], "The MDR?"),  # nothing left: keep the original
        ("What does MDRX mean?", [], "What does MDRX mean?"),  # whole words only
    ],
)
def test_resolve_finds_names_and_strips_them(catalog, query, ids, rest):
    out = catalog.resolve(query)
    assert out.doc_ids == ids
    if rest is not None:
        assert out.query == rest


def test_doc_filter():
    assert doc_filter([]) is None
    assert doc_filter(["a"]) == {"doc_id": "a"}
    assert doc_filter(["a", "b"]) == {"doc_id": {"$in": ["a", "b"]}}


def test_name_filter_wraps_retriever_and_respects_explicit_filter(catalog):
    inner = RecordingRetriever()
    wrapped = DocumentNameFilter(inner, catalog)
    wrapped.retrieve("How does MDCG 2019-11 define software?", k=3)
    assert inner.calls[-1] == ("How does define software?", 3, {"doc_id": "mdcg"})
    wrapped.retrieve("How does MDCG 2019-11 define software?", k=3, where={"category": "x"})
    assert inner.calls[-1] == ("How does MDCG 2019-11 define software?", 3, {"category": "x"})


def test_catalog_load(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("filename,doc_id,title,category,version,url\nf.pdf,d1,Doc One,cat,v1,http://x\n")
    aliases = tmp_path / "aliases.json"
    aliases.write_text(json.dumps({"_comment": "ignored", "d1": ["Doc One"]}))
    cat = DocumentCatalog.load(manifest, aliases)
    assert cat.get("d1").aliases == ("Doc One",) and cat.categories() == ["cat"]
    assert DocumentCatalog.load(manifest, tmp_path / "missing.json").get("d1").aliases == ()


# ---------- tools ----------


def toolbox(catalog, max_sources=8):
    retriever = RecordingRetriever()
    return ToolBox(retriever, catalog, SourceBook(max_sources), top_k=5), retriever


def test_search_uses_model_doc_id_and_strips_names(catalog):
    box, retriever = toolbox(catalog)
    result, record = box.execute(
        ToolCall("search_documents", {"query": "MDCG 2019-11 software", "doc_id": "mdcg"}), 1
    )
    assert result.ok and record.n_sources == 2
    assert retriever.calls[-1] == ("software", 5, {"doc_id": "mdcg"})


def test_search_name_in_query_becomes_filter(catalog):
    box, retriever = toolbox(catalog)
    box.execute(
        ToolCall(
            "search_documents", {"query": "How does MDCG 2019-11 define software?", "category": "eu_guidance"}
        ),
        1,
    )
    assert retriever.calls[-1] == ("How does define software?", 5, {"doc_id": "mdcg"})


def test_model_category_filter_is_ignored(catalog):
    box, retriever = toolbox(catalog)
    result, _ = box.execute(
        ToolCall("search_documents", {"query": "classification rules", "category": "fda_guidance"}), 1
    )
    assert result.ok and retriever.calls[-1][2] is None
    assert "category" not in box.tools["search_documents"].parameters


def test_search_treats_none_strings_as_missing(catalog):
    box, retriever = toolbox(catalog)
    result, _ = box.execute(
        ToolCall("search_documents", {"query": "sbom", "doc_id": "", "category": "none"}), 1
    )
    assert result.ok and retriever.calls[-1][2] is None


@pytest.mark.parametrize(
    "call, message",
    [
        (ToolCall("delete_everything", {}), "unknown tool"),
        (ToolCall("search_documents", {}), "needs: query"),
        (ToolCall("search_documents", {"query": "x", "doc_id": "made_up"}), "unknown doc_id"),
        (ToolCall("get_metadata", {"doc_id": "nope"}), "unknown doc_id"),
        (ToolCall("compare_documents", {"topic": "x", "doc_ids": ["mdcg"]}), "at least two"),
        (ToolCall("search_documents", {"_raw": "{bad"}), "not valid JSON"),
    ],
)
def test_bad_calls_return_errors_not_exceptions(catalog, call, message):
    box, _ = toolbox(catalog)
    result, record = box.execute(call, 1)
    assert not result.ok and message in result.text and record.error == result.text


def test_metadata_and_list_are_citable_sources(catalog):
    box, _ = toolbox(catalog)
    result, _ = box.execute(ToolCall("get_metadata", {"doc_id": "fda_ai"}), 1)
    assert result.text.startswith("[1]") and "Draft, January 7, 2025" in result.text
    source = box.book.results[0]
    assert source.doc_id == "catalog" and source.page == 0 and source.score == 1.0
    result, _ = box.execute(ToolCall("list_documents", {}), 2)
    assert "eu_mdr" in result.text and "mdcg" in result.text


def test_compare_searches_each_document(catalog):
    box, retriever = toolbox(catalog)
    result, record = box.execute(
        ToolCall("compare_documents", {"topic": "software under the MDR", "doc_ids": ["eu_mdr", "mdcg"]}), 1
    )
    assert [c[2] for c in retriever.calls] == [{"doc_id": "eu_mdr"}, {"doc_id": "mdcg"}]
    assert "MDR" not in retriever.calls[0][0]
    assert "== eu_mdr ==" in result.text and "== mdcg ==" in result.text and record.n_sources == 4


def test_source_book_numbers_globally_without_duplicates():
    book = SourceBook(max_sources=3)
    a, b, c, d = (chunk("x", p) for p in (1, 2, 3, 4))
    assert [n for n, _ in book.add([a, b])] == [1, 2]
    assert [n for n, _ in book.add([b, c, d])] == [2, 3]  # b keeps its number, d is over the limit
    assert book.full() and [r.page for r in book.results] == [1, 2, 3]


# ---------- agent loop ----------


def test_agent_starts_with_plain_rag_search_and_shows_it_to_the_model(catalog):
    agent, retriever, llm = make_agent(catalog, steps=[])
    out = agent.answer("What is an SBOM?")
    assert retriever.calls[0] == ("What is an SBOM?", 5, None)
    assert out.tool_calls[0].automatic and out.tool_calls[0].step == 0
    first_prompt = llm.tool_messages[0][1]["content"]
    assert first_prompt.startswith("What is an SBOM?") and "[1]" in first_prompt
    assert not out.refused and out.fallback is None and out.steps == 0


def test_model_tools_add_sources_after_the_initial_ones(catalog):
    agent, retriever, llm = make_agent(catalog, steps=[[ToolCall("search_documents", {"query": "sbom"})]])
    out = agent.answer("What is an SBOM?")
    assert out.steps == 1 and [r.automatic for r in out.tool_calls] == [True, False]
    assert [s.page for s in out.sources] == [1, 1, 2, 2]  # initial search first, then the model's
    assert "agent" in out.timings_ms and "generation" in out.timings_ms
    # The tool result was fed back to the model before its next decision.
    assert llm.tool_messages[1][-1]["role"] == "tool" and "[3]" in llm.tool_messages[1][-1]["content"]


def test_failing_model_calls_keep_the_initial_sources(catalog):
    agent, _, _ = make_agent(catalog, steps=[[ToolCall("search_documents", {"query": "x", "doc_id": "bad"})]])
    out = agent.answer("q")
    assert [r.ok for r in out.tool_calls] == [True, False] and not out.refused


def test_max_steps_bounds_the_loop(catalog):
    steps = [[ToolCall("search_documents", {"query": f"q{i}"})] for i in range(10)]
    agent, _, llm = make_agent(catalog, steps=steps, max_steps=2)
    out = agent.answer("q")
    assert out.steps == 2 and len(llm.tool_messages) == 2


def test_repeated_identical_call_is_not_executed_twice(catalog):
    call = ToolCall("search_documents", {"query": "sbom"})
    agent, retriever, llm = make_agent(
        catalog, steps=[[call], [call], [ToolCall("search_documents", {"query": "q"})]]
    )
    out = agent.answer("q")
    assert len(retriever.calls) == 2 and len(out.tool_calls) == 2  # initial search + one "sbom"
    assert "already made this call" in llm.tool_messages[2][-1]["content"]
    assert "already made this call" in llm.tool_messages[3][-1]["content"]  # same as the initial search


def test_low_scores_are_refused_before_generation(catalog):
    agent, _, _ = make_agent(catalog, steps=[[ToolCall("search_documents", {"query": "paris"})]], score=0.3)
    out = agent.answer("What is the capital of France?")
    assert out.refused and out.refusal_reason == "low_score"


def test_llm_refusal_is_detected(catalog):
    agent, _, _ = make_agent(catalog, steps=[[ToolCall("list_documents", {})]], answer=REFUSAL)
    assert agent.answer("q").refusal_reason == "llm"


def test_tool_calling_error_answers_from_the_initial_search(catalog):
    agent, retriever, _ = make_agent(catalog, error=LLMError("model does not support tools"))
    out = agent.answer("What is an SBOM?")
    assert out.fallback == "plain_rag" and not out.refused and len(retriever.calls) == 1


def test_unavailable_llm_is_raised(catalog):
    agent, _, _ = make_agent(catalog, error=LLMUnavailableError("down"))
    with pytest.raises(LLMUnavailableError):
        agent.answer("q")


def test_explicit_filter_skips_the_agent(catalog):
    agent, retriever, llm = make_agent(catalog)
    agent.answer("q", where={"doc_id": "mdcg"})
    assert llm.tool_messages == [] and retriever.calls[0][2] == {"doc_id": "mdcg"}


def test_system_prompt_lists_documents(catalog):
    prompt = system_prompt(catalog)
    assert "- mdcg: MDCG 2019-11 software guidance" in prompt and "DONE" in prompt


def test_invalid_arguments(catalog):
    agent, _, _ = make_agent(catalog)
    with pytest.raises(ValueError):
        agent.answer("  ")
    with pytest.raises(ValueError):
        Agent(agent.pipeline, agent.llm, catalog, max_steps=0)


# ---------- Ollama tool calls ----------


def client_replying(message: dict) -> OllamaClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["tools"] and body["stream"] is False
        return httpx.Response(200, json={"message": message})

    return OllamaClient("http://x", "m", transport=httpx.MockTransport(handler))


def test_chat_tools_parses_tool_calls():
    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "search_documents", "arguments": {"query": "sbom"}}},
            {"function": {"name": "list_documents", "arguments": "{}"}},
            {"function": {"name": "get_metadata", "arguments": "{broken"}},
        ],
    }
    reply = client_replying(msg).chat_tools([{"role": "user", "content": "q"}], [{"type": "function"}])
    assert reply.tool_calls == [
        ToolCall("search_documents", {"query": "sbom"}),
        ToolCall("list_documents", {}),
        ToolCall("get_metadata", {"_raw": "{broken"}),
    ]
    assert reply.message == msg


def test_chat_tools_plain_text_reply():
    reply = client_replying({"role": "assistant", "content": " DONE "}).chat_tools([], [{"type": "function"}])
    assert reply.content == "DONE" and reply.tool_calls == []


def test_catalog_only_questions_are_answered_from_catalog_facts(catalog):
    agent, _, _ = make_agent(catalog, steps=[[ToolCall("get_metadata", {"doc_id": "fda_ai"})]])
    out = agent.answer("Is the FDA AI guidance a draft?")
    assert [s.doc_id for s in out.sources] == ["catalog"]


class RefuseFirstLLM(ScriptedLLM):
    """Refuses the first answer prompt, answers the second (catalog attempt -> full retry)."""

    def __init__(self, steps):
        super().__init__(steps)
        self.answers = 0

    def chat(self, messages):
        self.answers += 1
        return REFUSAL if self.answers == 1 else "From the text [2]."


def test_refused_catalog_attempt_retries_with_all_sources_catalog_first(catalog):
    llm = RefuseFirstLLM([[ToolCall("get_metadata", {"doc_id": "eu_mdr"})]])
    agent = Agent(RagPipeline(RecordingRetriever(), llm, top_k=5, min_score=0.5), llm, catalog)
    out = agent.answer("From which date does the MDR apply?")
    assert not out.refused and llm.answers == 2
    assert out.sources[0].doc_id == "catalog" and len(out.sources) == 3
    assert "catalog_attempt" in out.timings_ms


def test_calls_differing_only_in_ignored_arguments_are_duplicates(catalog):
    steps = [[ToolCall("list_documents", {})], [ToolCall("list_documents", {"doc_id": "mdcg"})]]
    agent, _, llm = make_agent(catalog, steps=steps)
    out = agent.answer("Which documents do you have?")
    assert [r.name for r in out.tool_calls] == ["search_documents", "list_documents"]
    assert "already made this call" in llm.tool_messages[2][-1]["content"]
