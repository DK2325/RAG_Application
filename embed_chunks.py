"""Build the search index for the command-line tool from a PDF, Word or text file.

    python embed_chunks.py                  # indexes data.txt
    python embed_chunks.py report.pdf       # indexes another file
"""

from __future__ import annotations

import argparse
import logging
import sys
from time import perf_counter

from rag.client import NvidiaAPIError, NvidiaClient
from rag.config import ConfigError, Settings
from rag.documents import DocumentError, read_path, split_text
from rag.index import CHUNKS_FILE, INDEX_FILE, VectorIndex


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chunk and embed a document into a FAISS index.")
    parser.add_argument("document", nargs="?", default="data.txt", help="file to index (default: data.txt)")
    parser.add_argument("--output-dir", default=".", help="where to write the index (default: current folder)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show detailed logs")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )

    try:
        settings = Settings.from_env()
        text = read_path(args.document)
    except (ConfigError, DocumentError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Error: could not open '{args.document}': {exc.strerror or exc}", file=sys.stderr)
        return 2

    chunks = split_text(text, settings.chunk_size, settings.chunk_overlap)
    print(f"Embedding {len(chunks)} chunks from '{args.document}' with {settings.embed_model}...")
    started = perf_counter()
    try:
        index = VectorIndex.build(chunks, NvidiaClient(settings), settings.embed_model)
    except NvidiaAPIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    index.save(args.output_dir)
    print(
        f"Saved {index.size} vectors ({index.dim} dimensions) to {INDEX_FILE} and {CHUNKS_FILE} "
        f"in {perf_counter() - started:.1f}s."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
