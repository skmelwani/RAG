"""Ingest + index as functions, shared by scripts/ingest.py, scripts/index.py and the API's /ingest.

Re-running is cheap: PDFs are parsed again (seconds), but only chunks whose
content changed are re-embedded (sync_index compares content hashes).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from config import Settings
from ingest.chunker import chunk_pages
from ingest.cleaner import clean_pages
from ingest.loader import file_sha256, load_manifest, load_pdf
from ingest.models import Chunk

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    chunks: list[Chunk]
    documents: list[str] = field(default_factory=list)  # doc_ids ingested
    skipped: list[str] = field(default_factory=list)  # "file: reason"
    out_path: Path | None = None
    seconds: float = 0.0


def build_chunks(
    settings: Settings, chunk_size: int | None = None, overlap: int | None = None
) -> IngestResult:
    """Load every PDF in the manifest, clean it, and split it into chunks.

    One broken or missing file is skipped (and reported), not fatal.
    """
    from transformers import AutoTokenizer  # heavy import: only when ingesting

    chunk_size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    manifest = load_manifest(settings.manifest_path)
    start = time.perf_counter()
    result = IngestResult(chunks=[])

    on_disk = {p.name for p in settings.raw_dir.glob("*.pdf")}
    for name in sorted(on_disk - manifest.keys()):
        logger.warning("Skipping %s: not listed in %s", name, settings.manifest_path.name)
        result.skipped.append(f"{name}: not in manifest")

    tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)  # once, not per document
    for filename, row in manifest.items():
        path = settings.raw_dir / filename
        try:
            pages = load_pdf(path, row["doc_id"], row["title"], row["category"])
        except (FileNotFoundError, ValueError) as e:
            logger.error("Skipping %s: %s", filename, e)
            result.skipped.append(f"{filename}: {e}")
            continue
        pages = clean_pages(pages, has_line_numbers=row.get("strip_line_numbers") == "true")
        chunks = chunk_pages(pages, tokenizer, chunk_size, overlap, file_sha256(path))
        logger.info("%s: %d pages -> %d chunks", row["doc_id"], len(pages), len(chunks))
        result.chunks.extend(chunks)
        result.documents.append(row["doc_id"])
    result.seconds = time.perf_counter() - start
    return result


def write_chunks(chunks: list[Chunk], settings: Settings, chunk_size: int | None = None) -> Path:
    """Write data/processed/chunks_<size>.jsonl (one file per chunk size)."""
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.processed_dir / f"chunks_{chunk_size or settings.chunk_size}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")  # keeps "§" readable
    return out_path
