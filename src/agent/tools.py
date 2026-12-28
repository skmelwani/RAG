"""The agent's tools: JSON schemas the LLM sees, and the code that runs them.

Every tool returns text for the model AND structured sources. All sources from
all tool calls go into one SourceBook with global numbers [1]..[n], so the
final answer can cite any of them and citations are validated as in plain RAG.

A tool never raises for a bad call (unknown tool, missing argument, made-up
doc_id): it returns an error message, so the model can correct itself.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agent.catalog import DocumentCatalog, DocumentInfo, doc_filter
from generation.llm import ToolCall
from retrieval.retriever import Retriever
from retrieval.vector_store import SearchResult

SNIPPET_CHARS = 300  # the tool loop only decides what to fetch; the answer step sees full chunks
CATALOG_DOC_ID = "catalog"


class SourceBook:
    """All evidence collected in one agent run, numbered in order of arrival, without duplicates."""

    def __init__(self, max_sources: int = 8) -> None:
        self.max_sources = max_sources
        self.results: list[SearchResult] = []
        self._ids: set[str] = set()

    def add(self, results: list[SearchResult]) -> list[tuple[int, SearchResult]]:
        """Add new results (up to max_sources); return (number, result) for each one shown."""
        shown = []
        for r in results:
            if r.chunk_id in self._ids:
                shown.append((self.number_of(r.chunk_id), r))
            elif len(self.results) < self.max_sources:
                self.results.append(r)
                self._ids.add(r.chunk_id)
                shown.append((len(self.results), r))
        return shown

    def number_of(self, chunk_id: str) -> int:
        return next(i for i, r in enumerate(self.results, start=1) if r.chunk_id == chunk_id)

    def full(self) -> bool:
        return len(self.results) >= self.max_sources


@dataclass
class ToolResult:
    text: str  # what the model sees
    ok: bool = True
    n_sources: int = 0


@dataclass
class ToolCallRecord:
    """One logged tool call (the M7 spec: log every tool call)."""

    step: int
    name: str
    arguments: dict[str, Any]
    ok: bool
    n_sources: int
    ms: float
    error: str | None = None
    automatic: bool = False  # run by the code (fallback search), not chosen by the model


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the arguments
    run: Callable[..., ToolResult]
    required: tuple[str, ...] = field(default=())

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": list(self.required),
                },
            },
        }


def _empty(value: Any) -> bool:
    """Small models fill optional arguments with "", "none" or "null" instead of leaving them out."""
    if isinstance(value, str):
        return value.strip().lower() in ("", "none", "null", "n/a")
    return value is None or value == []


def _format_results(shown: list[tuple[int, SearchResult]]) -> str:
    lines = []
    for n, r in shown:
        snippet = " ".join(r.text.split())[:SNIPPET_CHARS]
        lines.append(f"[{n}] ({r.title}, p. {r.page}) {snippet}")
    return "\n".join(lines)


def _catalog_source(text: str) -> SearchResult:
    """Catalog facts as a citable source, so answers about the collection get citations too."""
    return SearchResult(
        chunk_id="catalog:" + hashlib.sha1(text.encode()).hexdigest()[:12],
        text=text,
        doc_id=CATALOG_DOC_ID,
        title="MedDoc document catalog",
        category="catalog",
        page=0,
        score=1.0,  # facts from the manifest, not a similarity: never blocked by MIN_SCORE
    )


def _describe(d: DocumentInfo) -> str:
    return (
        f"doc_id: {d.doc_id}\ntitle: {d.title}\ncategory: {d.category}\n"
        f"version: {d.version or 'unknown'}\nsource URL: {d.url or 'unknown'}"
    )


class ToolBox:
    """The tools of one agent run (they share its SourceBook)."""

    def __init__(
        self, retriever: Retriever, catalog: DocumentCatalog, book: SourceBook, top_k: int = 5
    ) -> None:
        self.retriever = retriever
        self.catalog = catalog
        self.book = book
        self.top_k = top_k
        ids = catalog.ids()
        self.tools: dict[str, Tool] = {
            t.name: t
            for t in [
                Tool(
                    "search_documents",
                    "Search the text of the regulatory documents. Use doc_id to search only one document.",
                    # No category filter: in the M7 evaluation the 3B model added
                    # category="fda_guidance" to almost every search, EU questions included.
                    {
                        "query": {"type": "string", "description": "what to look for, in plain words"},
                        "doc_id": {
                            "type": "string",
                            "enum": ids,
                            "description": "optional: only this document",
                        },
                    },
                    self.search_documents,
                    required=("query",),
                ),
                Tool(
                    "list_documents",
                    "List all available documents with doc_id, title, category and version.",
                    {},
                    self.list_documents,
                ),
                Tool(
                    "get_metadata",
                    "Get title, category, version (draft/final, date) and source URL of one document.",
                    {"doc_id": {"type": "string", "enum": ids}},
                    self.get_metadata,
                    required=("doc_id",),
                ),
                Tool(
                    "compare_documents",
                    "Search the same topic separately in two or more documents, to compare what each says.",
                    {
                        "topic": {"type": "string", "description": "what to compare"},
                        "doc_ids": {"type": "array", "items": {"type": "string", "enum": ids}},
                    },
                    self.compare_documents,
                    required=("topic", "doc_ids"),
                ),
            ]
        }

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    def normalize(self, call: ToolCall) -> ToolCall:
        """Drop arguments the tool does not have and empty ones ("none", ""), so that
        list_documents({"doc_id": "x"}) and list_documents({}) count as the same call."""
        tool = self.tools.get(call.name)
        if tool is None or "_raw" in call.arguments:
            return call
        args = {k: v for k, v in call.arguments.items() if k in tool.parameters and not _empty(v)}
        return ToolCall(call.name, args)

    def ordered_sources(self) -> list[SearchResult]:
        """Sources for the answer step: catalog facts first (authoritative for questions about the
        collection; small models favour the first sources), then the rest in order of arrival."""
        return sorted(self.book.results, key=lambda r: r.doc_id != CATALOG_DOC_ID)

    def execute(
        self, call: ToolCall, step: int, automatic: bool = False
    ) -> tuple[ToolResult, ToolCallRecord]:
        t0 = time.perf_counter()
        result = self._validate(call)
        if result is None:
            tool = self.tools[call.name]
            args = {k: v for k, v in call.arguments.items() if k in tool.parameters and not _empty(v)}
            result = tool.run(**args)
        record = ToolCallRecord(
            step=step,
            name=call.name,
            arguments=call.arguments,
            ok=result.ok,
            n_sources=result.n_sources,
            ms=(time.perf_counter() - t0) * 1000,
            error=None if result.ok else result.text,
            automatic=automatic,
        )
        return result, record

    def _validate(self, call: ToolCall) -> ToolResult | None:
        """An error ToolResult for a bad call, or None if the call can run."""
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolResult(f"Error: unknown tool {call.name!r}. Tools: {', '.join(self.tools)}.", ok=False)
        if "_raw" in call.arguments:
            return ToolResult("Error: the arguments were not valid JSON.", ok=False)
        missing = [p for p in tool.required if _empty(call.arguments.get(p))]
        if missing:
            return ToolResult(f"Error: {call.name} needs: {', '.join(missing)}.", ok=False)
        return None

    def _check_doc_ids(self, doc_ids: list[str]) -> str | None:
        unknown = [d for d in doc_ids if self.catalog.get(d) is None]
        if unknown:
            return f"Error: unknown doc_id {unknown}. Valid: {', '.join(self.catalog.ids())}."
        return None

    # ---------- the tools ----------

    def search_documents(
        self, query: str, doc_id: str | None = None, category: str | None = None
    ) -> ToolResult:
        if doc_id and (error := self._check_doc_ids([doc_id])):
            return ToolResult(error, ok=False)
        if category and category not in self.catalog.categories():
            return ToolResult(
                f"Error: unknown category {category!r}. Valid: {', '.join(self.catalog.categories())}.",
                ok=False,
            )
        # Always strip document names from the query (they pull in cover pages, see catalog.py).
        # Filter priority: the model's doc_id, then documents named in the query, then category.
        resolved = self.catalog.resolve(str(query))
        doc_ids = [doc_id] if doc_id else resolved.doc_ids
        where = doc_filter(doc_ids) or ({"category": category} if category else None)
        results = self.retriever.retrieve(resolved.query, k=self.top_k, where=where)
        if not results:
            return ToolResult("No results.", n_sources=0)
        shown = self.book.add(results)
        note = "" if not self.book.full() else "\n(Source limit reached: answer with what you have.)"
        return ToolResult(_format_results(shown) + note, n_sources=len(shown))

    def list_documents(self) -> ToolResult:
        text = "Available documents:\n" + self.catalog.describe()
        shown = self.book.add([_catalog_source(text)])
        return ToolResult(f"[{shown[0][0]}] {text}" if shown else text, n_sources=len(shown))

    def get_metadata(self, doc_id: str) -> ToolResult:
        if error := self._check_doc_ids([doc_id]):
            return ToolResult(error, ok=False)
        doc = self.catalog.get(doc_id)
        assert doc is not None
        text = _describe(doc)
        shown = self.book.add([_catalog_source(text)])
        return ToolResult(f"[{shown[0][0]}] {text}" if shown else text, n_sources=len(shown))

    def compare_documents(self, topic: str, doc_ids: list[str] | str) -> ToolResult:
        ids = [doc_ids] if isinstance(doc_ids, str) else list(dict.fromkeys(doc_ids))
        if len(ids) < 2:
            return ToolResult("Error: compare_documents needs at least two doc_ids.", ok=False)
        if error := self._check_doc_ids(ids):
            return ToolResult(error, ok=False)
        query = self.catalog.resolve(str(topic)).query
        per_doc = max(1, min(3, self.book.max_sources // len(ids)))
        blocks, total = [], 0
        for d in ids:
            shown = self.book.add(self.retriever.retrieve(query, k=per_doc, where=doc_filter([d])))
            total += len(shown)
            blocks.append(f"== {d} ==\n" + (_format_results(shown) or "No results."))
        return ToolResult("\n".join(blocks), n_sources=total)
