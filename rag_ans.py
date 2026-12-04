"""Ask questions from the command line, using the index built by embed_chunks.py.

    python rag_ans.py "Which vector databases are mentioned?"
    python rag_ans.py --doc-only "What is the capital of France?"
    python rag_ans.py                       # prompts for the question
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
from time import perf_counter

from rag.client import NvidiaAPIError, NvidiaClient
from rag.config import ConfigError, Settings
from rag.index import IndexMismatchError, VectorIndex
from rag.pipeline import AnswerSource, RAGPipeline, RAGResult

_HEADINGS = {
    AnswerSource.DOCUMENT: "Answer (from the document)",
    AnswerSource.TASK: "Result (from the document)",
    AnswerSource.GENERAL: "Answer (not in the document, so from general knowledge)",
    AnswerSource.NOT_FOUND: "Answer (document-only mode)",
}


def main(argv: list[str] | None = None) -> int:
    # Model output can contain characters the Windows console code page can't encode.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Answer a question using the indexed document.")
    parser.add_argument("question", nargs="?", help="the question to ask (prompts if omitted)")
    parser.add_argument(
        "--doc-only", action="store_true", help="answer only from the document, never from general knowledge"
    )
    parser.add_argument("--no-expand", action="store_true", help="search with the question only, no extra queries")
    parser.add_argument("--index-dir", default=".", help="folder containing the index (default: current folder)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show detailed logs")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )

    try:
        settings = Settings.from_env()
        index = VectorIndex.load(args.index_dir, expected_model=settings.embed_model)
    except (ConfigError, FileNotFoundError, IndexMismatchError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    question = args.question
    if question is None:
        try:
            question = input("Enter your question: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 2
    if not question.strip():
        print("Error: the question is empty.", file=sys.stderr)
        return 2

    pipeline = RAGPipeline(NvidiaClient(settings), settings)
    started = perf_counter()
    try:
        result = pipeline.answer(index, question, document_only=args.doc_only, expand=not args.no_expand)
    except NvidiaAPIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    _print_result(result, perf_counter() - started)
    return 0


def _print_result(result: RAGResult, elapsed: float) -> None:
    if len(result.queries) > 1:
        print("Search queries:")
        for query in result.queries:
            print(f"  - {query}")
        print()
    print(f"{_HEADINGS[result.source]}:\n")
    print(result.answer)
    if result.note:
        print(f"\nNote: {result.note}")
    if result.hits:
        print("\nSources:")
        for number, hit in enumerate(result.hits, start=1):
            preview = textwrap.shorten(hit.text, width=100, placeholder="...")
            print(f"  [{number}] (similarity {hit.score:.2f}) {preview}")
    steps = ", ".join(f"{name.replace('_', ' ')} {seconds:.1f}s" for name, seconds in result.timings.items())
    print(f"\nTime: {elapsed:.1f}s ({steps})")


if __name__ == "__main__":
    sys.exit(main())
