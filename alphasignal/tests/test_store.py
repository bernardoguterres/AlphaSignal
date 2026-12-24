"""Tests for embeddings and storage."""

import json
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from alphasignal.embeddings.cache import EmbeddingCache
from alphasignal.embeddings.embedder import Embedder
from alphasignal.ingestion import Chunk
from alphasignal.store.metadata_store import MetadataStore
from alphasignal.store.vector_store import VectorStore


@pytest.fixture
def test_config():
    """Provide test configuration."""
    return {
        "embeddings": {
            "model": "text-embedding-ada-002",
            "batch_size": 100,
            "max_retries": 3,
            "retry_delay": 1.0,
        }
    }


def test_vector_store_add_dedupes_against_existing_chunk_ids(tmp_path):
    """Regression test for the audit's confirmed FAISS/SQLite drift bug:
    add() previously had no dedup/upsert at all, so re-ingesting the same
    chunk (a retry, or a re-run of the same ticker) duplicated it in FAISS
    while MetadataStore.add_chunks() correctly deduped via session.merge() -
    len(vector_store) and metadata_store.count() would permanently drift
    apart. Re-adding an already-present chunk_id must now be a no-op on
    the vector side, matching the metadata side's upsert behavior."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)
    store.load()

    embeddings = np.random.rand(5, 1536).astype(np.float32)
    chunk_ids = [f"chunk_{i:03d}" for i in range(5)]

    store.add(embeddings, chunk_ids)
    assert len(store) == 5

    # Re-ingest the exact same chunks (simulates a retry / re-run) - must
    # NOT duplicate them.
    store.add(embeddings, chunk_ids)
    assert len(store) == 5
    assert len(store.chunk_ids) == 5

    # A mix of already-present and genuinely new chunk_ids: only the new
    # ones should be added.
    more_embeddings = np.random.rand(3, 1536).astype(np.float32)
    mixed_chunk_ids = ["chunk_000", "chunk_new_001", "chunk_new_002"]
    store.add(more_embeddings, mixed_chunk_ids)

    assert len(store) == 7  # 5 original + 2 genuinely new
    assert store.chunk_ids.count("chunk_000") == 1  # not duplicated
    assert "chunk_new_001" in store.chunk_ids
    assert "chunk_new_002" in store.chunk_ids


def test_vector_store_load_recovers_from_corrupted_index(tmp_path):
    """Test that load() falls back to a fresh index if the persisted files are corrupt."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    # Write garbage where the FAISS index and chunk_ids files are expected
    (index_dir / "index.faiss").write_text("not a valid faiss index")
    (index_dir / "chunk_ids.json").write_text("also not valid json")

    store = VectorStore(str(index_dir), dim=1536)
    store.load()

    # Should have recovered with an empty, usable index rather than raising
    assert len(store) == 0
    assert store.chunk_ids == []

    # And it should still be usable afterwards
    embeddings = np.random.rand(2, 1536).astype(np.float32)
    store.add(embeddings, ["a", "b"])
    assert len(store) == 2


def test_vector_store_save_without_index_warns_and_noops(tmp_path):
    """Test that save() is a safe no-op when the index hasn't been created yet."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)
    # Deliberately skip load()
    store.save()  # should not raise
    assert not (tmp_path / "index" / "index.faiss").exists()


def test_vector_store_add_raises_if_not_loaded(tmp_path):
    """Test that add() raises RuntimeError if load() was never called."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)

    with pytest.raises(RuntimeError):
        store.add(np.random.rand(1, 1536).astype(np.float32), ["a"])


def test_vector_store_add_empty_embeddings_is_noop(tmp_path):
    """Test that add() with zero embeddings does nothing."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)
    store.load()

    store.add(np.zeros((0, 1536), dtype=np.float32), [])

    assert len(store) == 0


def test_vector_store_add_mismatched_lengths_raises(tmp_path):
    """Test that mismatched embeddings/chunk_ids lengths raise ValueError."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)
    store.load()

    embeddings = np.random.rand(2, 1536).astype(np.float32)
    with pytest.raises(ValueError):
        store.add(embeddings, ["only_one_id"])


def test_vector_store_search_raises_if_not_loaded(tmp_path):
    """Test that search() raises RuntimeError if load() was never called."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)

    with pytest.raises(RuntimeError):
        store.search(np.random.rand(1536).astype(np.float32), k=5)


def test_vector_store_search_empty_index_returns_empty(tmp_path):
    """Test that searching an empty (but loaded) index returns no results."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)
    store.load()

    results = store.search(np.random.rand(1536).astype(np.float32), k=5)

    assert results == []


def test_vector_store_len_returns_zero_before_load(tmp_path):
    """Test that len() is 0 before load() is called."""
    store = VectorStore(str(tmp_path / "index"), dim=1536)
    assert len(store) == 0


def test_metadata_store_add_chunks_empty_list_is_noop(tmp_path):
    """Test that add_chunks does nothing (and doesn't error) for an empty list."""
    store = MetadataStore(str(tmp_path / "test.db"))
    store.add_chunks([])
    assert store.count() == 0


def test_metadata_store_get_chunk_returns_none_when_missing(tmp_path):
    """Test that get_chunk returns None for an unknown chunk_id."""
    store = MetadataStore(str(tmp_path / "test.db"))
    assert store.get_chunk("does_not_exist") is None


def test_metadata_store_get_chunks_by_ticker_filters_by_doc_type(tmp_path):
    """Test that get_chunks_by_ticker respects the optional doc_type filter."""
    store = MetadataStore(str(tmp_path / "test.db"))

    chunks = [
        Chunk(
            chunk_id="aapl_10k_0",
            ticker="AAPL",
            text="10-K chunk",
            token_count=10,
            doc_type="10-K",
            source="SEC EDGAR",
            section="item_1",
            date=date(2024, 1, 1),
            url=None,
            chunk_index=0,
            total_chunks=1,
        ),
        Chunk(
            chunk_id="aapl_news_0",
            ticker="AAPL",
            text="News chunk",
            token_count=10,
            doc_type="news",
            source="Reuters",
            section=None,
            date=date(2024, 1, 2),
            url="https://example.com",
            chunk_index=0,
            total_chunks=1,
        ),
    ]
    store.add_chunks(chunks)

    only_10k = store.get_chunks_by_ticker("AAPL", doc_type="10-K")
    assert len(only_10k) == 1
    assert only_10k[0].doc_type == "10-K"

    all_chunks = store.get_chunks_by_ticker("AAPL")
    assert len(all_chunks) == 2


def test_embedder_uses_cache(test_config, tmp_path):
    """Test that embedder uses cache to avoid redundant API calls."""
    cache_path = tmp_path / "cache.pkl"
    cache = EmbeddingCache(str(cache_path))

    # Create 7 chunks (5 cached + 2 new)
    chunks = [
        Chunk(
            chunk_id=f"chunk_{i:03d}",
            ticker="TEST",
            text=f"Text {i}",
            token_count=50,
            doc_type="news",
            source="Test",
            section=None,
            date=date.today(),
            url=f"http://test.com/{i}",
            chunk_index=i,
            total_chunks=7,
        )
        for i in range(7)
    ]

    # Pre-populate the cache for 5 of the 7 chunks WITH their real
    # content_hash - a genuine, trusted cache entry, not a hashless/
    # unknown-provenance one (see the dedicated legacy-entry tests for that
    # case, which must force re-embedding instead).
    for chunk in chunks[:5]:
        embedding = np.random.rand(1536).astype(np.float32)
        cache.set(chunk.chunk_id, embedding, content_hash=chunk.content_hash)

    # Mock OpenAI client initialization
    with patch("alphasignal.embeddings.embedder.OpenAI") as MockOpenAI:
        # Create embedder with cache
        embedder = Embedder(test_config, cache)

        # Mock OpenAI client to track calls
        mock_response = MagicMock()
        mock_response.data = [
            MagicMock(embedding=np.random.rand(1536).tolist()),
            MagicMock(embedding=np.random.rand(1536).tolist()),
        ]

        with patch.object(
            embedder.client.embeddings, "create", return_value=mock_response
        ) as mock_create:
            # Embed chunks
            result = embedder.embed_chunks(chunks)

            # Should have embeddings for all 7 chunks
            assert len(result) == 7

            # OpenAI API should only be called once for the 2 new chunks
            assert mock_create.call_count == 1

            # Verify it was called with only the 2 uncached texts
            call_args = mock_create.call_args
            assert len(call_args.kwargs["input"]) == 2


def test_embedding_cache_persists_across_instances(tmp_path):
    """Test that a saved cache can be reloaded by a fresh EmbeddingCache instance."""
    cache_path = tmp_path / "persist_cache.pkl"

    cache1 = EmbeddingCache(str(cache_path))
    embedding = np.random.rand(1536).astype(np.float32)
    cache1.set("chunk_persist", embedding, content_hash="hash_persist")
    cache1.save()

    # New instance should load the persisted cache from disk
    cache2 = EmbeddingCache(str(cache_path))
    assert len(cache2) == 1
    assert np.array_equal(
        cache2.get("chunk_persist", content_hash="hash_persist"), embedding
    )


def test_embedding_cache_handles_corrupted_file_gracefully(tmp_path):
    """Test that a corrupted cache file falls back to an empty cache instead of raising."""
    cache_path = tmp_path / "corrupt_cache.npy"
    # Write garbage directly to the derived vector/id paths the cache
    # actually reads from (cache_path itself is never read).
    cache_path.with_suffix(".npy").write_bytes(b"not a valid npy stream")
    cache_path.with_suffix(".json").write_text("not valid json")

    cache = EmbeddingCache(str(cache_path))

    assert len(cache) == 0


def test_embedder_embed_texts_empty_list_returns_empty_array(test_config):
    """Test that embed_texts([]) short-circuits without calling the API."""
    with patch("alphasignal.embeddings.embedder.OpenAI"):
        cache = MagicMock()
        embedder = Embedder(test_config, cache)

        result = embedder.embed_texts([])

    assert len(result) == 0


def test_embedder_retries_then_succeeds_after_transient_error(test_config, tmp_path):
    """Test that embed_texts retries on failure and succeeds on a later attempt."""
    cache = EmbeddingCache(str(tmp_path / "retry_cache.pkl"))

    with patch("alphasignal.embeddings.embedder.OpenAI"):
        embedder = Embedder(test_config, cache)
        embedder.retry_delay = 0.01  # keep the test fast

        success_response = MagicMock()
        success_response.data = [MagicMock(embedding=np.random.rand(1536).tolist())]

        with patch.object(
            embedder.client.embeddings,
            "create",
            side_effect=[Exception("transient error"), success_response],
        ) as mock_create, patch("alphasignal.embeddings.embedder.time.sleep"):
            result = embedder.embed_texts(["hello world"])

    assert mock_create.call_count == 2
    assert result.shape == (1, 1536)


def test_embedder_raises_after_exhausting_retries(test_config, tmp_path):
    """Test that embed_texts raises once max_retries is exhausted."""
    cache = EmbeddingCache(str(tmp_path / "fail_cache.pkl"))

    with patch("alphasignal.embeddings.embedder.OpenAI"):
        embedder = Embedder(test_config, cache)
        embedder.max_retries = 2
        embedder.retry_delay = 0.01

        with patch.object(
            embedder.client.embeddings,
            "create",
            side_effect=Exception("permanent failure"),
        ), patch("alphasignal.embeddings.embedder.time.sleep"):
            with pytest.raises(Exception, match="permanent failure"):
                embedder.embed_texts(["hello world"])


# --- Stale-embedding / content-fingerprint tests (objective 2) ---


def _chunk(chunk_id, text, chunk_index=0, total_chunks=1, ticker="AAPL"):
    return Chunk(
        chunk_id=chunk_id,
        ticker=ticker,
        text=text,
        token_count=len(text.split()),
        doc_type="10-K",
        source="SEC EDGAR",
        section="item_1",
        date=date(2024, 1, 1),
        url=None,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
    )


def test_embedding_cache_changed_content_triggers_reembedding(test_config, tmp_path):
    """Same chunk_id, changed text -> cache miss, re-embedded."""
    cache = EmbeddingCache(str(tmp_path / "cache"))

    with patch("alphasignal.embeddings.embedder.OpenAI"):
        embedder = Embedder(test_config, cache)

        original = _chunk("doc_0000", "Original filing text.")
        amended = _chunk("doc_0000", "Amended filing text with new numbers.")

        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=np.random.rand(1536).tolist())]

        with patch.object(
            embedder.client.embeddings, "create", return_value=mock_response
        ) as mock_create:
            embedder.embed_chunks([original])
            assert mock_create.call_count == 1

            embedder.embed_chunks([amended])
            assert mock_create.call_count == 2, (
                "Changed content under the same chunk_id must re-embed, "
                "not return the stale cached vector"
            )
