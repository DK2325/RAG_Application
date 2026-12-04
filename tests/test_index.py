import json

import numpy as np
import pytest

from rag.index import CHUNKS_FILE, INDEX_FILE, IndexMismatchError, VectorIndex

CHUNKS = [
    "FAISS is a library for vector similarity search.",
    "Chroma is an open source vector database.",
    "Bananas are rich in potassium.",
]


@pytest.fixture
def index(fake_client):
    return VectorIndex.build(CHUNKS, fake_client, "fake-model")


def test_k_larger_than_index_returns_each_chunk_once(index, fake_client):
    # The original app asked FAISS for 5 results from a 1-chunk document and got -1 padding,
    # which became the last chunk repeated. Now k is capped and results are distinct.
    hits = index.search(fake_client.embed(["vector database"], "query"), k=10)
    assert len(hits) == len(CHUNKS)
    assert len({hit.chunk_id for hit in hits}) == len(CHUNKS)
    assert all(hit.chunk_id >= 0 for hit in hits)


def test_single_chunk_document(fake_client):
    index = VectorIndex.build(["Only one chunk here."], fake_client, "fake-model")
    hits = index.search(fake_client.embed(["chunk"], "query"), k=5)
    assert [hit.text for hit in hits] == ["Only one chunk here."]


def test_results_are_ranked_and_merged_across_queries(index, fake_client):
    queries = fake_client.embed(["vector similarity search library", "open source vector database"], "query")
    hits = index.search(queries, k=2)
    assert {hit.chunk_id for hit in hits} == {0, 1}
    assert hits[0].score >= hits[1].score


def test_duplicate_chunk_text_is_returned_once(fake_client):
    index = VectorIndex.build(["Same text.", "Same text.", "Other text."], fake_client, "fake-model")
    hits = index.search(fake_client.embed(["same text"], "query"), k=3)
    assert [hit.text for hit in hits].count("Same text.") == 1


def test_query_dimension_mismatch_is_reported(index):
    with pytest.raises(IndexMismatchError, match="dimensions"):
        index.search(np.ones((1, 7), dtype=np.float32), k=2)


def test_save_and_load_round_trip(index, tmp_path, fake_client):
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path, expected_model="fake-model")
    assert loaded.chunks == CHUNKS
    assert (loaded.size, loaded.dim) == (index.size, index.dim)
    query = fake_client.embed(["potassium bananas"], "query")
    assert loaded.search(query, k=1)[0].chunk_id == index.search(query, k=1)[0].chunk_id


def test_load_rejects_a_different_embedding_model(index, tmp_path):
    index.save(tmp_path)
    with pytest.raises(IndexMismatchError, match="Rebuild"):
        VectorIndex.load(tmp_path, expected_model="another-model")


def test_load_rejects_mismatched_files(index, tmp_path):
    index.save(tmp_path)
    metadata = json.loads((tmp_path / CHUNKS_FILE).read_text(encoding="utf-8"))
    metadata["chunks"].append("extra chunk")
    (tmp_path / CHUNKS_FILE).write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(IndexMismatchError):
        VectorIndex.load(tmp_path)


def test_load_missing_index_explains_how_to_build(tmp_path):
    with pytest.raises(FileNotFoundError, match="embed_chunks.py"):
        VectorIndex.load(tmp_path)
    assert not (tmp_path / INDEX_FILE).exists()


def test_cannot_build_empty_index(fake_client):
    with pytest.raises(ValueError):
        VectorIndex.build([], fake_client, "fake-model")
