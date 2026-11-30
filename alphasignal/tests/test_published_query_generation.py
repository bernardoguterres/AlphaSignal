"""Offline coverage for a long-lived query worker sharing an ingestion store."""

import json
from dataclasses import replace
from datetime import date
from unittest.mock import patch

import numpy as np
import pytest

from alphasignal.generation import GenerationResult
from alphasignal.ingestion import Chunk
from alphasignal.ingestion.pipeline import IngestionPipeline
from alphasignal.store.metadata_store import MetadataStore
from alphasignal.store.vector_store import VectorStore
from alphasignal.tests import test_api

client = test_api.client


def test_query_adopts_publications_from_separate_ingestion_store(client):
    state = client.app.state.app_state
    reader = state.pipeline.vector_store
    writer = VectorStore(str(reader.index_path))
    writer.load()
    metadata = MetadataStore(str(state.pipeline.metadata_store.db_path))
    with patch("alphasignal.ingestion.pipeline.SemanticChunker"):
        ingestion = IngestionPipeline(
            state.config,
            embedder=state.pipeline.embedder,
            metadata_store=metadata,
            vector_store=writer,
        )

    vector = np.eye(1, reader.dim, dtype=np.float32)[0]
    chunk = Chunk(
        chunk_id="synthetic_filing_0000",
        ticker="AAPL",
        text="Robotics production doubled.",
        token_count=3,
        doc_type="10-K",
        source="Synthetic filing",
        section="item_7",
        date=date(2026, 3, 1),
        url=None,
        chunk_index=0,
        total_chunks=1,
        source_id="synthetic_filing",
        period_end=date(2025, 12, 31),
    )
    amended = replace(
        chunk,
        text="Robotics shipments doubled.",
        period_end=date(2025, 9, 30),
        content_hash="",
    )

    def query():
        response = client.post(
            "/query/",
            json={
                "query": "manufacturing capacity",
                "ticker_filter": "AAPL",
                "top_k": 2,
            },
        )
        assert response.status_code == 200, response.text
        return response.json()

    def assert_dense_citation(result, expected):
        assert [item["excerpt"] for item in result["citations"]] == [expected.text]
        assert result["retrieval"]["dense_raw_hits"] == 1
        assert result["retrieval"]["sparse_hits"] == 0

    with (
        patch.object(state.pipeline.embedder, "embed_texts", return_value=[vector]),
        patch.object(
            state.reranker, "rerank", side_effect=lambda query, chunks, **kw: chunks
        ),
        patch.object(
            state.generator,
            "generate",
            side_effect=lambda query, chunks: GenerationResult(
                "synthetic", chunks, 0, 0, "stub"
            ),
        ),
    ):
        assert query()["citations"] == []
        ingestion.store_chunks([chunk], {chunk.chunk_id: vector})
        assert writer.generation == 0
        assert_dense_citation(query(), chunk)
        assert state.retriever.bm25_chunks[chunk.chunk_id] == chunk
        assert state.retriever.fiscal_year_end("AAPL") == (12, 31)

        ingestion.store_chunks([amended], {amended.chunk_id: vector})
        assert writer.generation == 1
        assert_dense_citation(query(), amended)
        assert state.retriever.bm25_chunks[amended.chunk_id] == amended
        assert state.retriever.fiscal_year_end("AAPL") == (9, 30)

        sparse_index = state.retriever.bm25_index
        with patch.object(reader, "writer", side_effect=AssertionError("writer lock")):
            assert_dense_citation(query(), amended)
        assert state.retriever.bm25_index is sparse_index


@pytest.mark.parametrize("old_manifest", [False, True], ids=["with-id", "without-id"])
def test_query_adopts_republished_generation_after_recovery(client, old_manifest):
    state = client.app.state.app_state
    reader = state.pipeline.vector_store
    metadata = MetadataStore(str(state.pipeline.metadata_store.db_path))
    original_vector, repaired_vector = np.eye(2, reader.dim, dtype=np.float32)
    chunk = Chunk(
        chunk_id="recovered_filing_0000",
        ticker="AAPL",
        text="Robotics production doubled.",
        token_count=3,
        doc_type="10-K",
        source="Synthetic filing",
        section="item_7",
        date=date(2026, 3, 1),
        url=None,
        chunk_index=0,
        total_chunks=1,
        source_id="recovered_filing",
    )
    amended = replace(chunk, text="Robotics production paused.", content_hash="")
    repaired = replace(chunk, text="Robotics production resumed.", content_hash="")

    def open_writer():
        store = VectorStore(str(reader.index_path))
        store.load()
        with patch("alphasignal.ingestion.pipeline.SemanticChunker"):
            pipeline = IngestionPipeline(
                state.config,
                embedder=state.pipeline.embedder,
                metadata_store=metadata,
                vector_store=store,
            )
        return store, pipeline

    def query_excerpts():
        response = client.post(
            "/query/",
            json={"query": "manufacturing capacity", "ticker_filter": "AAPL"},
        )
        assert response.status_code == 200, response.text
        return [citation["excerpt"] for citation in response.json()["citations"]]

    writer, ingestion = open_writer()
    ingestion.store_chunks([chunk], {chunk.chunk_id: original_vector})
    ingestion.store_chunks([amended], {chunk.chunk_id: original_vector})
    marker = reader.index_path / "manifest.json"
    before = json.loads(marker.read_text())
    if old_manifest:
        before.pop("publication_id", None)
        marker.write_text(json.dumps(before))

    with (
        patch.object(
            state.pipeline.embedder, "embed_texts", return_value=[repaired_vector]
        ),
        patch.object(
            state.reranker, "rerank", side_effect=lambda query, chunks, **kw: chunks
        ),
        patch.object(
            state.generator,
            "generate",
            side_effect=lambda query, chunks: GenerationResult(
                "synthetic", chunks, 0, 0, "stub"
            ),
        ),
    ):
        assert query_excerpts() == [amended.text]
        assert reader.generation == writer.generation == 1
        before_id = before.get("publication_id")
        assert old_manifest == (before_id is None)
        assert reader.publication_key == (1, before_id)
        previous_bm25 = state.retriever.bm25_index
        (reader.index_path / "chunk_ids.g1.json").unlink()

        recovered_writer, recovery_ingestion = open_writer()
        assert recovered_writer.generation == 0
        recovery_ingestion.store_chunks([repaired], {chunk.chunk_id: repaired_vector})
        assert recovered_writer.generation == 2
        assert reader.publication_key == (1, before_id)
        after = json.loads(marker.read_text())
        after_id = after.pop("publication_id", None)
        assert after == {
            "generation": 2,
            "previous_generation": 0,
            "vector_count": 1,
            "dim": reader.dim,
        }

        assert query_excerpts() == [repaired.text]
        assert after_id and after_id != before_id
        assert reader.publication_key == (2, after_id)
        assert reader.search_with_hashes(repaired_vector) == [
            (chunk.chunk_id, 1.0, repaired.content_hash),
        ]
        assert state.retriever.bm25_index is not previous_bm25
        assert state.retriever.bm25_chunks[chunk.chunk_id] == repaired


@pytest.mark.parametrize("fault", ["missing_manifest", "missing_pair", "invalid_pair"])
def test_refresh_retains_loaded_generation_until_publication_is_complete(
    tmp_path, fault
):
    writer = VectorStore(str(tmp_path), dim=2)
    reader = VectorStore(str(tmp_path), dim=2)
    writer.load()
    vector = np.array([1, 0], dtype=np.float32)
    assert writer.add(np.array([vector]), ["old"], {"old": "old-hash"})
    reader.load()
    assert writer.add(np.array([vector]), ["new"], {"new": "new-hash"})

    path = tmp_path / (
        "manifest.json" if fault == "missing_manifest" else "chunk_ids.g1.json"
    )
    contents = path.read_bytes()
    if fault == "invalid_pair":
        path.write_text("[]")
    else:
        path.unlink()

    reader.refresh_published_generation()
    assert reader.generation == 0
    assert reader.search_with_hashes(vector) == [("old", 1.0, "old-hash")]

    path.write_bytes(contents)
    reader.refresh_published_generation()
    assert reader.generation == 1
    assert {hit[0] for hit in reader.search_with_hashes(vector)} == {"old", "new"}
