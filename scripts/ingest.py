"""Ingest all PDFs listed in the manifest into a JSONL file of chunks.

Usage (from the project root, venv active):
    python scripts/ingest.py                    # settings from .env
    python scripts/ingest.py --chunk-size 510 --overlap 64  # override for an experiment
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time
from pathlib import Path

# Make src/ importable when running this file directly. Once the project is
# an installable package (M9, pyproject.toml), this line can go.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import get_settings  # noqa: E402
from ingest.runner import build_chunks, write_chunks  # noqa: E402

logger = logging.getLogger("ingest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDFs into chunks.")
    parser.add_argument("--chunk-size", type=int, help="override CHUNK_SIZE")
    parser.add_argument("--overlap", type=int, help="override CHUNK_OVERLAP")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # The Hugging Face client logs every HTTP request at INFO; that's noise here.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    chunk_size = args.chunk_size or settings.chunk_size
    overlap = args.overlap if args.overlap is not None else settings.chunk_overlap

    result = build_chunks(settings, chunk_size, overlap)
    all_chunks = result.chunks
    if not all_chunks:
        logger.error("No chunks produced. Check %s and the manifest.", settings.raw_dir)
        sys.exit(1)
    out_path = write_chunks(all_chunks, settings, chunk_size)
    start = time.perf_counter() - result.seconds  # so the log below reports the full time
    sizes = [c.n_tokens for c in all_chunks]
    logger.info(
        "Wrote %d chunks to %s in %.1fs (tokens: mean %.0f, median %.0f, max %d)",
        len(all_chunks),
        out_path,
        time.perf_counter() - start,
        statistics.mean(sizes),
        statistics.median(sizes),
        max(sizes),
    )


if __name__ == "__main__":
    main()
