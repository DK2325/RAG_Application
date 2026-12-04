"""Streamlit web app: upload a document and ask questions about it.

    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import streamlit as st

from rag.client import NvidiaAPIError, NvidiaClient
from rag.config import ConfigError, Settings
from rag.documents import SUPPORTED_EXTENSIONS, DocumentError, read_document, split_text
from rag.index import VectorIndex
from rag.pipeline import AnswerSource, RAGPipeline, RAGResult

SAMPLE_DOCUMENT = Path(__file__).with_name("data.txt")

_SOURCE_LABELS = {
    AnswerSource.DOCUMENT: ("Answered from the document", st.success),
    AnswerSource.TASK: ("Done using the document", st.success),
    AnswerSource.GENERAL: ("Not found in the document, so this answer comes from general knowledge", st.warning),
    AnswerSource.NOT_FOUND: ("Not found in the document", st.info),
}


def _use_streamlit_secret() -> None:
    """On Streamlit Community Cloud the key is stored in st.secrets rather than the environment."""
    if os.getenv("NVIDIA_API_KEY"):
        return
    try:
        key = st.secrets.get("NVIDIA_API_KEY")
    except Exception:  # no secrets file configured
        return
    if key:
        os.environ["NVIDIA_API_KEY"] = str(key)


@st.cache_resource(show_spinner=False)
def get_services() -> tuple[Settings, NvidiaClient, RAGPipeline]:
    settings = Settings.from_env()
    client = NvidiaClient(settings)
    return settings, client, RAGPipeline(client, settings)


@st.cache_data(show_spinner=False, max_entries=32)
def index_document(
    file_hash: str, file_name: str, _data: bytes, embed_model: str, chunk_size: int, chunk_overlap: int
) -> tuple[str, list[str], np.ndarray]:
    """Read, chunk and embed a document.

    Cached on the file's SHA-256 hash plus the model and chunk settings, so asking more questions
    about the same file never re-embeds it. The raw bytes are excluded from the cache key.
    """
    text = read_document(file_name, _data)
    chunks = split_text(text, chunk_size, chunk_overlap)
    _, client, _ = get_services()
    return text, chunks, client.embed(chunks, "passage")


def main() -> None:
    st.set_page_config(page_title="Document Q&A", page_icon="📄")
    st.title("Document Q&A")
    st.caption("Ask questions about a PDF, Word or text file. Answers come from the document, with sources.")

    _use_streamlit_secret()
    try:
        settings, _, pipeline = get_services()
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Document")
        uploaded = st.file_uploader(
            "Upload a file", type=[extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS]
        )
        document_only = st.checkbox(
            "Use only the uploaded document",
            value=uploaded is not None,
            help="When on, questions the document can't answer get 'Not mentioned in the document'. "
            "When off, they're answered from the model's general knowledge, clearly labelled.",
        )
        expand = st.checkbox(
            "Search with extra related queries",
            value=True,
            help="Asks the model for a few rephrasings of your question to find more relevant passages. "
            "Skipped automatically for short documents.",
        )

    if uploaded is not None:
        file_name, data = uploaded.name, uploaded.getvalue()
    else:
        file_name, data = SAMPLE_DOCUMENT.name, SAMPLE_DOCUMENT.read_bytes()
        st.info("No file uploaded, so questions are answered from the sample document (data.txt).")

    try:
        with st.spinner("Reading and indexing the document..."):
            text, chunks, embeddings = index_document(
                hashlib.sha256(data).hexdigest(),
                file_name,
                data,
                settings.embed_model,
                settings.chunk_size,
                settings.chunk_overlap,
            )
    except DocumentError as exc:
        st.error(str(exc))
        st.stop()
    except NvidiaAPIError as exc:
        st.error(f"Could not index the document. {exc}")
        st.stop()

    index = VectorIndex.from_embeddings(chunks, embeddings, settings.embed_model)
    st.sidebar.caption(f"{file_name}: {len(text):,} characters in {len(chunks)} chunks")

    with st.form("question_form"):
        question = st.text_input(
            "Question or task", placeholder="e.g. Which vector databases are mentioned? or: Summarize this document"
        )
        submitted = st.form_submit_button("Get answer", type="primary")

    if not submitted:
        return
    if not question.strip():
        st.warning("Type a question first.")
        return

    try:
        with st.spinner("Finding the answer..."):
            result = pipeline.answer(
                index, question, document_only=document_only, document_text=text, expand=expand
            )
    except NvidiaAPIError as exc:
        st.error(str(exc))
        return
    _show_result(result)


def _show_result(result: RAGResult) -> None:
    label, show = _SOURCE_LABELS[result.source]
    show(label)
    st.markdown(result.answer)
    if result.note:
        st.caption(result.note)

    if result.hits:
        with st.expander(f"Sources ({len(result.hits)})"):
            for number, hit in enumerate(result.hits, start=1):
                st.markdown(f"**[{number}]** similarity {hit.score:.2f}")
                st.text(hit.text)
    if len(result.queries) > 1:
        with st.expander("Search queries used"):
            for query in result.queries:
                st.markdown(f"- {query}")
    steps = " · ".join(f"{name.replace('_', ' ')} {seconds:.1f}s" for name, seconds in result.timings.items())
    st.caption(f"Time: {steps}")


main()
