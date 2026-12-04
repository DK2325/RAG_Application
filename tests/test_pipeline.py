import pytest

from conftest import FakeClient
from rag.client import NvidiaAPIError
from rag.index import VectorIndex
from rag.pipeline import (
    MAX_TASK_CHARS,
    NOT_FOUND,
    AnswerSource,
    RAGPipeline,
    is_not_found,
    is_task_request,
    parse_queries,
)

CHUNKS = [
    "RAG stands for Retrieval-Augmented Generation.",
    "Vectors are stored in a vector database such as FAISS or Chroma.",
    "The retrieved chunks are passed to the language model as context.",
    "Bananas are rich in potassium and fibre.",
    "The Eiffel Tower is in Paris.",
]


def build(client, chunks=CHUNKS):
    return VectorIndex.build(chunks, client, "fake-model")


# --- Task detection ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "request_text",
    [
        "Summarize this document",
        "Can you summarise the key points?",
        "Please rewrite the text in plain English",
        "Give me a summary",
        "List the main points",
        "Describe this document",
        "What is this document about?",
        "Create an outline of the report",
        "tl;dr",
    ],
)
def test_whole_document_tasks(request_text):
    assert is_task_request(request_text)


@pytest.mark.parametrize(
    "question",
    [
        "What does RAG stand for?",
        "Who is the specialist mentioned?",  # contained "list"
        "What is the playlist feature?",  # contained "list"
        "How do I create an index?",  # contained "create"
        "What format does the index use?",  # contained "format"
        "Which databases are listed?",  # contained "list"
        "Explain how chunks are embedded",  # a specific question, better answered by retrieval
        "Describe the retrieval step",
        "Compare FAISS and Chroma",
        "",
    ],
)
def test_questions_are_not_tasks(question):
    assert not is_task_request(question)


# --- Helpers ----------------------------------------------------------------------------


def test_parse_queries_handles_list_formats_and_duplicates():
    reply = "1. First query\n2) second query\n- First Query\n* \"Third query\"\n\n**Fourth query**\n5. Fifth\n6. Sixth"
    assert parse_queries(reply, "Original?", limit=4) == [
        "Original?", "First query", "second query", "Third query", "Fourth query",
    ]


def test_parse_queries_with_empty_reply_keeps_the_question():
    assert parse_queries("", "Original?") == ["Original?"]


@pytest.mark.parametrize(
    "answer, expected",
    [
        (NOT_FOUND, True),
        ("not mentioned in the document", True),
        ("**Not mentioned in the document.**", True),
        ("FAISS is used. Chroma is not mentioned in the document.", False),
        ("FAISS and Chroma [2]", False),
    ],
)
def test_is_not_found(answer, expected):
    assert is_not_found(answer) is expected


# --- Answering --------------------------------------------------------------------------


def test_answer_from_document_with_expansion(settings):
    client = FakeClient(replies=["1. vector database names\n2. FAISS Chroma storage", "FAISS and Chroma [1]."])
    result = RAGPipeline(client, settings).answer(build(client), "Which vector databases?", document_only=True)

    assert result.source is AnswerSource.DOCUMENT
    assert result.answer == "FAISS and Chroma [1]."
    assert result.queries == ["Which vector databases?", "vector database names", "FAISS Chroma storage"]
    assert any("FAISS" in hit.text for hit in result.hits)
    assert len(result.hits) == settings.top_k
    expansion_call, answer_call = client.chat_calls
    assert expansion_call["reasoning_effort"] == "none"
    assert answer_call["reasoning_effort"] == "low"
    # All queries are embedded in a single request.
    assert client.embed_calls[-1] == (result.queries, "query")


def test_empty_expansion_falls_back_to_the_question(settings):
    client = FakeClient(replies=["", "Answer [1]"])
    result = RAGPipeline(client, settings).answer(build(client), "What does RAG stand for?", document_only=True)
    assert result.queries == ["What does RAG stand for?"]
    assert result.source is AnswerSource.DOCUMENT


def test_expansion_api_error_falls_back_to_the_question(settings):
    class FailingExpansion(FakeClient):
        def chat(self, messages, **kwargs):
            if not self.chat_calls:
                self.chat_calls.append({})
                raise NvidiaAPIError("rate limited", status=429)
            return super().chat(messages, **kwargs)

    client = FailingExpansion(replies=["Answer [1]"])
    result = RAGPipeline(client, settings).answer(build(client), "What does RAG stand for?", document_only=True)
    assert result.queries == ["What does RAG stand for?"]
    assert result.answer == "Answer [1]"


def test_expansion_is_skipped_for_small_documents(settings):
    client = FakeClient(replies=["Answer [1]"])
    index = build(client, CHUNKS[:2])  # fewer chunks than top_k
    result = RAGPipeline(client, settings).answer(index, "What is RAG?", document_only=True)
    assert len(client.chat_calls) == 1  # only the answer call
    assert len(result.hits) == 2


def test_document_only_mode_never_uses_general_knowledge(settings):
    client = FakeClient(replies=["1. capital of France", NOT_FOUND])
    result = RAGPipeline(client, settings).answer(build(client), "What is the capital of Germany?", document_only=True)
    assert result.source is AnswerSource.NOT_FOUND
    assert result.answer == NOT_FOUND
    assert result.hits == []
    assert len(client.chat_calls) == 2


def test_hybrid_mode_falls_back_to_general_knowledge(settings):
    client = FakeClient(replies=["1. capital of Germany", NOT_FOUND, "Berlin."])
    result = RAGPipeline(client, settings).answer(build(client), "What is the capital of Germany?", document_only=False)
    assert result.source is AnswerSource.GENERAL
    assert result.answer == "Berlin."
    assert "general_answer" in result.timings
    assert client.chat_calls[-1]["messages"][-1]["content"] == "What is the capital of Germany?"


def test_empty_final_answer_is_an_error(settings):
    client = FakeClient(replies=["1. q", ""])
    with pytest.raises(NvidiaAPIError, match="empty answer"):
        RAGPipeline(client, settings).answer(build(client), "What is RAG?", document_only=True)


def test_task_runs_on_the_whole_document_without_retrieval(settings):
    client = FakeClient(replies=["A summary."])
    index = build(client)
    client.embed_calls.clear()
    result = RAGPipeline(client, settings).answer(
        index, "Summarize this document", document_only=True, document_text="FULL DOCUMENT TEXT"
    )
    assert result.source is AnswerSource.TASK
    assert result.answer == "A summary."
    assert client.embed_calls == []
    assert "FULL DOCUMENT TEXT" in client.chat_calls[0]["messages"][-1]["content"]


def test_task_on_a_huge_document_uses_the_most_relevant_chunks(settings):
    client = FakeClient(replies=["1. key points", "A summary."])
    result = RAGPipeline(client, settings).answer(
        build(client), "Summarize this document", document_only=True, document_text="x" * (MAX_TASK_CHARS + 1)
    )
    assert result.source is AnswerSource.TASK
    assert result.hits
    assert "too long" in result.note


def test_empty_question_is_rejected(settings, fake_client):
    with pytest.raises(ValueError):
        RAGPipeline(fake_client, settings).answer(build(fake_client), "   ", document_only=True)
