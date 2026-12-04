"""A FAISS vector index over document chunks, with search and save/load."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import numpy as np

if TYPE_CHECKING:
    from .client import NvidiaClient

INDEX_FILE = "faiss_index.bin"
CHUNKS_FILE = "text_chunks.json"
_FORMAT_VERSION = 1


class IndexMismatchError(RuntimeError):
    """The saved index doesn't match the current embedding model or is damaged."""


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    text: str
    score: float  # cosine similarity, higher is more relevant


class VectorIndex:
    """Cosine-similarity search over chunks (inner product on L2-normalised vectors)."""

    def __init__(self, index: faiss.Index, chunks: list[str], embed_model: str) -> None:
        if index.ntotal != len(chunks):
            raise IndexMismatchError(
                f"The index holds {index.ntotal} vectors but there are {len(chunks)} chunks."
            )
        self._index = index
        self.chunks = chunks
        self.embed_model = embed_model

    @property
    def size(self) -> int:
        return self._index.ntotal

    @property
    def dim(self) -> int:
        return self._index.d

    @classmethod
    def from_embeddings(cls, chunks: list[str], embeddings: np.ndarray, embed_model: str) -> VectorIndex:
        if not chunks:
            raise ValueError("Cannot build an index without chunks.")
        vectors = np.array(embeddings, dtype=np.float32, copy=True)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(f"Expected {len(chunks)} embeddings, got an array of shape {vectors.shape}.")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, list(chunks), embed_model)

    @classmethod
    def build(cls, chunks: list[str], client: NvidiaClient, embed_model: str) -> VectorIndex:
        return cls.from_embeddings(chunks, client.embed(chunks, "passage"), embed_model)

    def search(self, query_vectors: np.ndarray, k: int) -> list[SearchHit]:
        """Return up to k distinct chunks, best first, merged across all query vectors.

        Never asks FAISS for more results than there are chunks, so there are no empty (-1)
        slots, and each chunk (and each identical chunk text) appears at most once.
        """
        queries = np.array(np.atleast_2d(query_vectors), dtype=np.float32, copy=True)
        if self.size == 0 or k <= 0 or queries.shape[0] == 0:
            return []
        if queries.shape[1] != self.dim:
            raise IndexMismatchError(
                f"Query vectors have {queries.shape[1]} dimensions but the index has {self.dim}. "
                "The index was built with a different embedding model; rebuild it."
            )
        faiss.normalize_L2(queries)
        k = min(k, self.size)
        scores, ids = self._index.search(queries, k)

        best: dict[int, float] = {}
        for row_scores, row_ids in zip(scores, ids):
            for score, chunk_id in zip(row_scores, row_ids):
                if chunk_id < 0:
                    continue
                chunk_id = int(chunk_id)
                if score > best.get(chunk_id, float("-inf")):
                    best[chunk_id] = float(score)

        hits: list[SearchHit] = []
        seen_texts: set[str] = set()
        for chunk_id, score in sorted(best.items(), key=lambda item: item[1], reverse=True):
            text = self.chunks[chunk_id]
            if text in seen_texts:
                continue
            seen_texts.add(text)
            hits.append(SearchHit(chunk_id, text, score))
            if len(hits) == k:
                break
        return hits

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / INDEX_FILE))
        metadata = {
            "format_version": _FORMAT_VERSION,
            "embed_model": self.embed_model,
            "dim": self.dim,
            "chunks": self.chunks,
        }
        (directory / CHUNKS_FILE).write_text(json.dumps(metadata, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, expected_model: str | None = None) -> VectorIndex:
        directory = Path(directory)
        index_path, chunks_path = directory / INDEX_FILE, directory / CHUNKS_FILE
        missing = [p.name for p in (index_path, chunks_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"No index found in '{directory}' (missing {', '.join(missing)}). "
                "Build one first with: python embed_chunks.py"
            )

        try:
            metadata = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = metadata["chunks"]
            saved_dim = int(metadata["dim"])
            saved_model = metadata["embed_model"]
        except (ValueError, KeyError, TypeError) as exc:
            raise IndexMismatchError(f"'{chunks_path}' is damaged; rebuild the index.") from exc

        index = faiss.read_index(str(index_path))
        if index.d != saved_dim:
            raise IndexMismatchError(
                f"'{index_path}' has {index.d} dimensions but '{chunks_path}' says {saved_dim}; rebuild the index."
            )
        if expected_model and saved_model != expected_model:
            raise IndexMismatchError(
                f"The index was built with '{saved_model}' but EMBED_MODEL is '{expected_model}'. "
                "Rebuild it with: python embed_chunks.py"
            )
        return cls(index, list(chunks), saved_model)
