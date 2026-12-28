"""What documents exist, and which ones a question names.

The catalog comes from data/manifest.csv (title, category, version, url) plus
config/document_aliases.json (the names people type: "MDR", "MDCG 2019-11").

Why name detection lives in code, not in the LLM: in M6 we found that a
document name inside the search words hurts retrieval ("How does MDCG 2019-11
define software?" pulls in the cover pages that repeat the name), while the
same question without the name, filtered to that document, ranks the right
page first. A 3B model asked to use a doc_id filter mostly keeps the name in
the query instead, so the search tool does the conversion itself.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from retrieval.bm25 import tokenize
from retrieval.retriever import Retriever
from retrieval.vector_store import SearchResult


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    title: str
    category: str
    version: str = ""
    url: str = ""
    aliases: tuple[str, ...] = ()


@dataclass
class Resolved:
    """A query with document names removed, and the documents they named."""

    query: str
    doc_ids: list[str] = field(default_factory=list)


_MARK = "\x00"
# Words that only point at the removed name: "under the", "described in", "of the", "according to".
_LEAD_IN = re.compile(
    r"(?:\b(?:under|in|of|from|by|according to|described in|described)\s+)?(?:\bthe\s+)?\x00",
    re.IGNORECASE,
)


class DocumentCatalog:
    def __init__(self, documents: list[DocumentInfo]) -> None:
        self.documents = {d.doc_id: d for d in documents}
        # Longest alias first, so "EU MDR" wins over "MDR" and both are removed once.
        pairs = [(alias, d.doc_id) for d in documents for alias in d.aliases]
        pairs.sort(key=lambda p: len(p[0]), reverse=True)
        self._patterns = [
            (re.compile(rf"(?<![\w/-]){re.escape(alias)}(?![\w/-])", re.IGNORECASE), doc_id)
            for alias, doc_id in pairs
        ]

    @classmethod
    def load(cls, manifest_path: Path, aliases_path: Path | None = None) -> DocumentCatalog:
        aliases: dict[str, list[str]] = {}
        if aliases_path and aliases_path.exists():
            raw = json.loads(aliases_path.read_text(encoding="utf-8"))
            aliases = {k: v for k, v in raw.items() if not k.startswith("_")}
        with manifest_path.open(newline="", encoding="utf-8") as f:
            docs = [
                DocumentInfo(
                    doc_id=row["doc_id"],
                    title=row["title"],
                    category=row["category"],
                    version=row.get("version", ""),
                    url=row.get("url", ""),
                    aliases=tuple(aliases.get(row["doc_id"], [])),
                )
                for row in csv.DictReader(f)
            ]
        return cls(docs)

    def get(self, doc_id: str) -> DocumentInfo | None:
        return self.documents.get(doc_id)

    def ids(self) -> list[str]:
        return list(self.documents)

    def categories(self) -> list[str]:
        return sorted({d.category for d in self.documents.values()})

    def resolve(self, query: str) -> Resolved:
        """Find document names in `query`; return the query without them and the doc_ids.

        "How does MDCG 2019-11 define software?" -> ("How does define software?", ["mdcg_2019_11"])
        The leftover grammar is harmless: BM25 ignores it and embeddings barely notice.
        """
        original = query.strip()
        doc_ids: list[str] = []
        for pattern, doc_id in self._patterns:
            if pattern.search(query):
                query = pattern.sub(_MARK, query)
                if doc_id not in doc_ids:
                    doc_ids.append(doc_id)
        if not doc_ids:
            return Resolved(query=query.strip())
        query = _LEAD_IN.sub(" ", query)  # "under the MDR" -> "", not "under the"
        query = re.sub(r"\s+([?,.;:])", r"\1", " ".join(query.split()))
        query = re.sub(r"^[,;:]\s*|([,;:])\s*(?=[,;:?.])", "", query).strip(" ,")
        if not tokenize(query):  # "About the MDR?" leaves nothing to search for
            query = original
        return Resolved(query=query, doc_ids=doc_ids)

    def describe(self) -> str:
        """One line per document, for the agent's system prompt and list_documents."""
        return "\n".join(
            f"- {d.doc_id}: {d.title} ({d.category}; {d.version})" for d in self.documents.values()
        )


def doc_filter(doc_ids: list[str]) -> dict[str, Any] | None:
    if not doc_ids:
        return None
    return {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}


class DocumentNameFilter:
    """Retriever wrapper: a document named in the query becomes a filter (and leaves the query).

    An explicit `where` from the caller (e.g. --doc-id) wins and is used unchanged.
    """

    def __init__(self, inner: Retriever, catalog: DocumentCatalog) -> None:
        self.inner = inner
        self.catalog = catalog

    def retrieve(self, query: str, k: int, where: dict[str, Any] | None = None) -> list[SearchResult]:
        if where is not None:
            return self.inner.retrieve(query, k=k, where=where)
        resolved = self.catalog.resolve(query)
        return self.inner.retrieve(resolved.query, k=k, where=doc_filter(resolved.doc_ids))

