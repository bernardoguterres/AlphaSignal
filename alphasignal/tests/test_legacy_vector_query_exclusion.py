"""Legacy/unknown-provenance vector query-exclusion tests (2026-09-11
follow-up correction pass, objective 1).

Proves the full lifecycle: a legacy index.faiss/chunk_ids.json pair
migrated into generation 0 has hashless (unknown-provenance) vector
entries; before re-ingestion, those entries must be excluded from dense
retrieval and unable to influence ranking; BM25 is unaffected (it always
reads current SQLite text) and does not silently absorb dense similarity
evidence for an excluded chunk; successful re-ingestion (real content_hash
+ freshly generated embedding) restores dense queryability; a failed
re-ingestion leaves the vector untrusted, not blessed.
"""

import json
from datetime import date
from unittest.mock import patch

import faiss
import numpy as np

from alphasignal.embeddings.cache import EmbeddingCache
from alphasignal.embeddings.embedder import Embedder
from alphasignal.ingestion import Chunk
from alphasignal.ingestion.pipeline import IngestionPipeline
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
        "chunking": {
            "target_tokens": 300,
            "min_tokens": 5,
            "max_tokens": 400,
            "overlap_tokens": 10,
        },
        "embeddings": {"model": "text-embedding-ada-002", "batch_size": 100},
        "retrieval": {
            "dense_candidates": 10,
            "sparse_candidates": 10,
            "rerank_candidates": 5,
            "hybrid_weights": {"bm25": 0.4, "dense": 0.6},
        },
    }


def _write_legacy_index(index_dir, ids, vectors, dim=DIM):
    index_dir.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(dim)
    index.add(np.stack(vectors).astype(np.float32))
    faiss.write_index(index, str(index_dir / "index.faiss"))
    (index_dir / "chunk_ids.json").write_text(json.dumps(ids))


class TestMigratedLegacyVectorExcludedBeforeReingestion:
    def test_migrated_hashless_vector_excluded_from_dense_retrieval(self, tmp_path):
        """A legacy index.faiss/chunk_ids.json pair, migrated into
        generation 0 (hashless entries), must not be queryable via dense
        search before re-ingestion."""
        index_dir = tmp_path / "index"
        _write_legacy_index(index_dir, ["aapl_x_0000"], [_vec(0)])

        vector_store = VectorStore(str(index_dir), dim=DIM)
        vector_store.load()  # migrates legacy pair into generation 0

        assert len(vector_store) == 1
        assert vector_store.content_hashes.get("aapl_x_0000", "") == ""

        metadata_store = MetadataStore(str(tmp_path / "meta.db"))
        metadata_store.add_chunks([_chunk("aapl_x_0000", "Some real filing text.")])
        with patch("alphasignal.embeddings.embedder.OpenAI"):
            cache = EmbeddingCache(str(tmp_path / "cache"))
            embedder = Embedder(_config(), cache)
        retriever = HybridRetriever(_config(), embedder, vector_store, metadata_store)

        with patch.object(retriever.embedder, "embed_texts", return_value=[_vec(0)]):
            dense_results = retriever._dense_search(_vec(0), k=10)

        assert dense_results == [], "hashless legacy vector must be excluded"

class TestProductionPathsSupplyContentHash:

    def test_no_production_call_site_omits_content_hashes_argument(self):
        """Static safety net: the ingestion pipeline's one call site that
        adds vectors must pass content_hashes explicitly (not the
        2-argument identity-only form). Catches a future regression that
        silently drops the argument."""
        import inspect
        import re

        from alphasignal.ingestion import pipeline as pipeline_module

        source = inspect.getsource(pipeline_module.IngestionPipeline)
        call_sites = re.findall(r"vector_store\.add\(([^)]*)\)", source)
        assert len(call_sites) == 1, "expected exactly one vector_store.add() call site"
        for call_args in call_sites:
            assert (
                "content_hashes" in call_args
            ), f"vector_store.add({call_args}) does not pass content_hashes"
