"""Retrieval-augmented question answering, shared by the web app and the CLI."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter

from .client import NvidiaAPIError, NvidiaClient
from .config import Settings
from .index import SearchHit, VectorIndex

log = logging.getLogger(__name__)

NOT_FOUND = "Not mentioned in the document."
MAX_EXPANSIONS = 4
# Documents up to this size go to the model whole for tasks like "summarize this document"
# (about 50k tokens). Longer ones fall back to their most relevant chunks.
MAX_TASK_CHARS = 200_000
TASK_FALLBACK_K = 20

EXPANSION_MAX_TOKENS = 1024
ANSWER_MAX_TOKENS = 4096
GENERAL_MAX_TOKENS = 2048

_EXPANSION_PROMPT = """Rewrite the question below as {n} short, varied search queries for finding the relevant \
passages in a document. Use different wordings and cover any sub-questions. Reply with a numbered list of \
queries only, with no other text.

Question: {question}"""

_ANSWER_SYSTEM = f"""You answer questions using only the numbered context passages you are given.
- Do not use outside knowledge.
- Cite the passages you rely on, like [1] or [2][3].
- If the passages do not contain the answer, reply with exactly: {NOT_FOUND}"""

_TASK_SYSTEM = f"""You carry out the user's request using only the document you are given.
- Base everything on the document's content and do not add outside facts.
- If the document has nothing relevant to the request, reply with exactly: {NOT_FOUND}"""

_GENERAL_SYSTEM = "You are a helpful, accurate assistant. Answer clearly and concisely."


class AnswerSource(str, Enum):
    DOCUMENT = "document"  # answered from retrieved passages
    TASK = "task"  # a task such as a summary, run over the document
    GENERAL = "general"  # not in the document, answered from general knowledge
    NOT_FOUND = "not_found"  # not in the document, and document-only mode is on


@dataclass
class RAGResult:
    answer: str
    source: AnswerSource
    queries: list[str] = field(default_factory=list)
    hits: list[SearchHit] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    note: str | None = None


# --- Task detection -------------------------------------------------------------------------

_POLITE_PREFIX = re.compile(
    r"^(?:(?:please|pls|kindly)\b[\s,]*"
    r"|(?:can|could|would|will) you\s+(?:please\s+)?"
    r"|i(?:'d| would) like you to\s+|i want you to\s+|help me\s+)+"
)
# Verbs that only make sense applied to the whole document.
_WHOLE_DOCUMENT_VERBS = frozenset({
    "summarize", "summarise", "rewrite", "rephrase", "paraphrase", "translate", "outline",
    "proofread", "condense", "shorten", "tldr", "tl;dr",
})
# Verbs that are a task only when the request points at the document as a whole.
_TASK_VERBS = frozenset({
    "explain", "describe", "list", "extract", "analyze", "analyse", "compare", "generate",
    "create", "format", "convert", "improve", "simplify", "give", "write", "make", "provide", "draft",
})
_WHOLE_DOCUMENT_REFERENCE = re.compile(
    r"\b(?:this|the|whole|entire|full|uploaded)\s+(?:document|doc|file|text|pdf|paper|article|report|content)s?\b"
    r"|\b(?:key|main)\s+(?:points|ideas|takeaways|findings|topics)\b"
    r"|\b(?:summary|overview|outline|tl;?dr)\b"
)
_ABOUT_DOCUMENT = re.compile(
    r"^what(?:'s| is) (?:this|the) (?:document|doc|file|text|pdf|paper|article|report) about\b"
)


def is_task_request(question: str) -> bool:
    """True for requests about the whole document ("summarize this"), not questions about a detail.

    Only the leading verb counts, so "Which databases are listed?" or "Who is the specialist?"
    are questions, while "Summarize the report" and "List the key points" are tasks.
    """
    text = " ".join(question.lower().split()).strip(" ?!.")
    if not text:
        return False
    if _ABOUT_DOCUMENT.match(text):
        return True
    text = _POLITE_PREFIX.sub("", text)
    match = re.match(r"[a-z;]+", text)
    verb = match.group(0) if match else ""
    if verb in _WHOLE_DOCUMENT_VERBS:
        return True
    return verb in _TASK_VERBS and bool(_WHOLE_DOCUMENT_REFERENCE.search(text))


# --- Helpers --------------------------------------------------------------------------------

_LIST_MARKER = re.compile(r"^\s*(?:\d+\s*[.)]|[-*•])\s*")


def parse_queries(reply: str, question: str, limit: int = MAX_EXPANSIONS) -> list[str]:
    """Turn the model's numbered list into queries. The original question always comes first."""
    queries = [question]
    seen = {question.casefold()}
    for line in reply.splitlines():
        query = _LIST_MARKER.sub("", line).strip().strip("*\"'").strip()
        if len(query) < 3 or query.casefold() in seen:
            continue
        seen.add(query.casefold())
        queries.append(query)
        if len(queries) > limit:
            break
    return queries


def is_not_found(answer: str) -> bool:
    normalized = re.sub(r"[^a-z ]+", "", answer.lower()).strip()
    return normalized.startswith(NOT_FOUND.lower().rstrip("."))


def format_context(hits: list[SearchHit]) -> str:
    return "\n\n".join(f"[{number}] {hit.text}" for number, hit in enumerate(hits, start=1))


# --- Pipeline -------------------------------------------------------------------------------


class RAGPipeline:
    def __init__(self, client: NvidiaClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    def expand_query(self, question: str) -> list[str]:
        """Ask the model for alternative search queries. Falls back to the question alone on any failure."""
        try:
            reply = self._client.chat(
                [{"role": "user", "content": _EXPANSION_PROMPT.format(n=MAX_EXPANSIONS, question=question)}],
                max_tokens=EXPANSION_MAX_TOKENS,
                temperature=0.5,
                reasoning_effort=self._settings.expansion_reasoning,
            )
        except NvidiaAPIError as exc:
            log.warning("Query expansion failed, searching with the question only: %s", exc)
            return [question]
        if not reply:
            log.warning("Query expansion returned nothing, searching with the question only")
        return parse_queries(reply, question)

    def retrieve(
        self, index: VectorIndex, question: str, *, k: int | None = None, expand: bool = True
    ) -> tuple[list[str], list[SearchHit]]:
        k = k or self._settings.top_k
        # When every chunk will be returned anyway, extra queries can't change the result.
        queries = self.expand_query(question) if expand and index.size > k else [question]
        hits = index.search(self._client.embed(queries, "query"), k)
        return queries, hits

    def answer(
        self,
        index: VectorIndex,
        question: str,
        *,
        document_only: bool,
        document_text: str | None = None,
        expand: bool = True,
    ) -> RAGResult:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")
        if is_task_request(question):
            return self._run_task(index, question, document_text, expand=expand)

        timings: dict[str, float] = {}
        started = perf_counter()
        queries, hits = self.retrieve(index, question, expand=expand)
        timings["retrieval"] = perf_counter() - started

        if hits:
            started = perf_counter()
            reply = self._client.chat(
                [
                    {"role": "system", "content": _ANSWER_SYSTEM},
                    {"role": "user", "content": f"Context:\n{format_context(hits)}\n\nQuestion: {question}"},
                ],
                max_tokens=ANSWER_MAX_TOKENS,
                temperature=0.2,
                reasoning_effort=self._settings.answer_reasoning,
            )
            timings["answer"] = perf_counter() - started
            if not reply:
                raise NvidiaAPIError("The model returned an empty answer. Please try again.")
            if not is_not_found(reply):
                return RAGResult(reply, AnswerSource.DOCUMENT, queries, hits, timings)

        if document_only:
            return RAGResult(NOT_FOUND, AnswerSource.NOT_FOUND, queries, [], timings)

        started = perf_counter()
        reply = self._client.chat(
            [{"role": "system", "content": _GENERAL_SYSTEM}, {"role": "user", "content": question}],
            max_tokens=GENERAL_MAX_TOKENS,
            temperature=0.3,
            reasoning_effort=self._settings.answer_reasoning,
        )
        timings["general_answer"] = perf_counter() - started
        if not reply:
            raise NvidiaAPIError("The model returned an empty answer. Please try again.")
        return RAGResult(reply, AnswerSource.GENERAL, queries, [], timings)

    def _run_task(
        self, index: VectorIndex, task: str, document_text: str | None, *, expand: bool
    ) -> RAGResult:
        timings: dict[str, float] = {}
        text = document_text if document_text is not None else "\n\n".join(index.chunks)
        queries: list[str] = [task]
        hits: list[SearchHit] = []
        note = None

        if len(text) > MAX_TASK_CHARS:
            started = perf_counter()
            queries, hits = self.retrieve(index, task, k=TASK_FALLBACK_K, expand=expand)
            timings["retrieval"] = perf_counter() - started
            text = format_context(hits)
            note = (
                f"The document is too long to process in one pass, so this used its "
                f"{len(hits)} most relevant sections."
            )

        started = perf_counter()
        reply = self._client.chat(
            [
                {"role": "system", "content": _TASK_SYSTEM},
                {"role": "user", "content": f"Document:\n{text}\n\nRequest: {task}"},
            ],
            max_tokens=ANSWER_MAX_TOKENS,
            temperature=0.3,
            reasoning_effort=self._settings.answer_reasoning,
        )
        timings["answer"] = perf_counter() - started
        if not reply:
            raise NvidiaAPIError("The model returned an empty answer. Please try again.")
        if is_not_found(reply):
            return RAGResult(NOT_FOUND, AnswerSource.NOT_FOUND, queries, [], timings, note)
        return RAGResult(reply, AnswerSource.TASK, queries, hits, timings, note)
