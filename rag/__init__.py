"""Retrieval-augmented question answering over your documents, using NVIDIA's hosted models.

Modules:
    config     settings from environment variables / .env
    client     the NVIDIA API client (embeddings and chat)
    documents  reading PDF, Word and text files, and chunking
    index      the FAISS vector index
    pipeline   query expansion, retrieval and answering

Submodules are imported directly (``from rag.pipeline import RAGPipeline``) so that the
command-line tool doesn't pay for loading the PDF, Word and text-splitting libraries.
"""
