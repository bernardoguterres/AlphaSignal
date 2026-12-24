"""Cross-store (SQLite/FAISS/cache) query-time consistency tests (2026-09-11
correction pass, objective 3).

Proves that a detectable mismatch between a FAISS vector's known
content_hash and its chunk's current SQLite content_hash is excluded from
dense search results - the retriever must never present a candidate whose
vector was computed from different text than what actually gets returned
as the match. Uses small, deterministic, orthonormal local embeddings only.
"""

from datetime import date
from unittest.mock import patch

import numpy as np

from alphasignal.embeddings.cache import EmbeddingCache
from alphasignal.embeddings.embedder import Embedder
from alphasignal.ingestion import Chunk
from alphasignal.retrieval.retriever import HybridRetriever
from alphasignal.store.metadata_store import MetadataStore
from alphasignal.store.vector_store import VectorStore

DIM = 8


def _vec(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i % DIM] = 1.0
    return v


def _chunk(chunk_id, text, ticker="AAPL"):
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
        chunk_index=0,
        total_chunks=1,
    )


def _config():
    return {
        "embeddings": {"model": "text-embedding-ada-002", "batch_size": 100},
        "retrieval": {
            "dense_candidates": 10,
            "sparse_candidates": 10,
            "rerank_candidates": 5,
            "hybrid_weights": {"bm25": 0.4, "dense": 0.6},
        },
    }


def _make_retriever(tmp_path, dim=DIM):
    vector_store = VectorStore(str(tmp_path / "index"), dim=dim)
    vector_store.load()
    metadata_store = MetadataStore(str(tmp_path / "meta.db"))

    with patch("alphasignal.embeddings.embedder.OpenAI"):
        cache = EmbeddingCache(str(tmp_path / "cache"))
        embedder = Embedder(_config(), cache)

    retriever = HybridRetriever(_config(), embedder, vector_store, metadata_store)
    return retriever, vector_store, metadata_store


class TestCrossStoreConsistencyAtQueryTime:

    def test_faiss_newer_than_sqlite_excludes_stale_pairing(self, tmp_path):
        """FAISS holds a vector/hash for content that SQLite hasn't caught
        up to yet (the reverse direction of staleness) - also excluded,
        since the mismatch check is symmetric on "known and different,"
        not directional."""
        retriever, vector_store, metadata_store = _make_retriever(tmp_path)

        chunk = _chunk("aapl_y_0000", "Text version one.")
        metadata_store.add_chunks([chunk])

        # FAISS is seeded with a hash that does NOT match the chunk's
        # current SQLite hash - simulating FAISS somehow being ahead of
        # (or simply divergent from) SQLite.
        vector_store.add(
            np.array([_vec(1)]), ["aapl_y_0000"], {"aapl_y_0000": "some_other_hash"}
        )

        with patch.object(retriever.embedder, "embed_texts", return_value=[_vec(1)]):
            dense_results = retriever._dense_search(_vec(1), k=10)

        assert dense_results == []
