from __future__ import annotations

import re
import zlib

import numpy as np
import pytest

from rag.config import Settings


class FakeClient:
    """Offline stand-in for NvidiaClient: bag-of-words embeddings and scripted chat replies."""

    dim = 128

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = list(replies or [])
        self.chat_calls: list[dict] = []
        self.embed_calls: list[tuple[list[str], str]] = []

    def embed(self, texts, input_type):
        self.embed_calls.append((list(texts), input_type))
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dim] += 1.0
            vectors[row, 0] += 0.01  # never an all-zero vector
        return vectors

    def chat(self, messages, **kwargs):
        self.chat_calls.append({"messages": list(messages), **kwargs})
        return self.replies.pop(0) if self.replies else ""


@pytest.fixture
def settings() -> Settings:
    return Settings(api_key="test-key", chunk_size=200, chunk_overlap=20, top_k=3, max_retries=2)


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()
