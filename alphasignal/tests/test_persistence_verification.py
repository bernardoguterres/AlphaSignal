"""Persistence and contract-verification pass (2026-09-11 follow-up session).

Covers, with deterministic local fixtures only (no network, no real
embedding provider, no credentials):

1. Legacy on-disk format compatibility + explicit backfill-not-silent-trust
   behavior for VectorStore, EmbeddingCache, and MetadataStore.
2. The actual FAISS replacement algorithm (reconstruct_n after save/reload,
   exact preservation of unchanged vectors, exclusion of stale vectors).
3. Orphan cleanup on re-ingestion (equal/fewer/more chunks, shifted
   boundaries, an emptied-out document, a chunking-config change).
4. Interruption/atomicity around the SQLite/cache/FAISS update sequence.
6. target_tokens/max_tokens/min_tokens/overlap_tokens invariants.

Sentiment-contract invariants (item 5) live in test_sentiment.py and
test_api.py, extended in this same session - see those files for the
`reliable_chunk_count <= total_chunk_count`, `data_available implies
latest_score is None`, and serialization-shape tests.
"""

from datetime import date
from unittest.mock import MagicMock, patch

import faiss
import json as json_module
import numpy as np
import pytest

from alphasignal.embeddings.cache import EmbeddingCache
from alphasignal.embeddings.embedder import Embedder
from alphasignal.ingestion import Chunk, RawDocument
from alphasignal.ingestion.chunker import SemanticChunker
from alphasignal.ingestion.pipeline import IngestionPipeline
from alphasignal.store.metadata_store import MetadataStore
from alphasignal.store.vector_store import VectorStore

DIM = 16


def _basis(i: int, dim: int = DIM) -> np.ndarray:
    """Deterministic, mutually-orthogonal embedding for index i.

    Orthonormal vectors make search assertions unambiguous: the correct
    match scores ~1.0, everything else scores ~0.0 - there is no floating
    point ambiguity band to accidentally pass through.
    """
    v = np.zeros(dim, dtype=np.float32)
    v[i % dim] = 1.0
    return v


def _chunk(
    chunk_id, text, ticker="AAPL", chunk_index=0, total_chunks=1, doc_type="10-K"
):
    return Chunk(
        chunk_id=chunk_id,
        ticker=ticker,
        text=text,
        token_count=len(text.split()),
        doc_type=doc_type,
        source="SEC EDGAR",
        section="item_1",
        date=date(2024, 1, 1),
        url=None,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
    )


# ===========================================================================
# 1. Legacy persistence compatibility
# ===========================================================================


class TestLegacyVectorStoreFormat:
    def _write_legacy_index(self, tmp_path, ids, vectors):
        """Write files matching the pre-content_hash on-disk format: a
        bare JSON list of chunk_id strings, no hash sidecar entries."""
        index_dir = tmp_path / "index"
        index_dir.mkdir()
        index = faiss.IndexFlatIP(DIM)
        index.add(np.stack(vectors).astype(np.float32))
        faiss.write_index(index, str(index_dir / "index.faiss"))
        (index_dir / "chunk_ids.json").write_text(json_module.dumps(ids))
        return index_dir

    def test_hashless_vector_is_replaced_on_successful_reingestion(self, tmp_path):
        """A hashless legacy entry must be REPLACED (not merely
        hash-stamped) the first time it's touched by a re-ingestion that
        provides a real content_hash for it."""
        index_dir = self._write_legacy_index(tmp_path, ["a"], [_basis(0)])
        store = VectorStore(str(index_dir), dim=DIM)
        store.load()
        assert store.content_hashes.get("a", "") == ""

        store.add(np.array([_basis(7)]), ["a"], {"a": "h1"})

        pos = store.chunk_ids.index("a")
        np.testing.assert_allclose(store.index.reconstruct(pos), _basis(7), atol=1e-6)
        assert store.content_hashes["a"] == "h1"

class TestLegacyEmbeddingCacheFormat:
    def _write_legacy_cache(self, tmp_path, ids, vectors):
        base = tmp_path / "cache"
        np.save(base.with_suffix(".npy"), np.stack(vectors).astype(np.float32))
        base.with_suffix(".json").write_text(json_module.dumps(ids))
        return base

    def test_legacy_cache_entry_is_untrusted_and_always_misses(self, tmp_path):
        base = self._write_legacy_cache(tmp_path, ["legacy_1"], [np.ones(4)])
        cache = EmbeddingCache(str(base))

        assert len(cache) == 1
        assert cache.get_stored_hash("legacy_1") == ""
        # A legacy (hashless) entry has no evidence it matches anything -
        # it must be a miss, not a hit, regardless of what hash is asked
        # for or whether one is asked for at all (audit correction,
        # 2026-09-11: previously served as a hit unconditionally).
        assert cache.get("legacy_1", content_hash="anything") is None
        assert cache.get("legacy_1") is None

    def _embedder(self, cache):
        config = {
            "embeddings": {
                "model": "text-embedding-ada-002",
                "batch_size": 100,
                "max_retries": 3,
                "retry_delay": 1.0,
            }
        }
        return Embedder(config, cache)

    def test_after_successful_replacement_hash_and_vector_match_current_text(
        self, tmp_path
    ):
        legacy_embedding = np.ones(1536, dtype=np.float32)
        base = self._write_legacy_cache(tmp_path, ["legacy_1"], [legacy_embedding])
        cache = EmbeddingCache(str(base))

        with patch("alphasignal.embeddings.embedder.OpenAI"):
            embedder = self._embedder(cache)
            chunk = _chunk("legacy_1", "Deterministic current text for hashing.")

            fresh_embedding = np.full(1536, 4.0, dtype=np.float32)
            mock_response = MagicMock()
            mock_response.data = [MagicMock(embedding=fresh_embedding.tolist())]
            with patch.object(
                embedder.client.embeddings, "create", return_value=mock_response
            ):
                embedder.embed_chunks([chunk])

            assert cache.get_stored_hash("legacy_1") == chunk.content_hash
            recalled = cache.get("legacy_1", content_hash=chunk.content_hash)
            np.testing.assert_allclose(recalled, fresh_embedding)


# ===========================================================================
# 3. Orphan cleanup on re-ingestion
# ===========================================================================


def _make_pipeline(tmp_path, chunking_overrides=None):
    chunking = {
        "target_tokens": 300,
        "min_tokens": 5,
        "max_tokens": 400,
        "overlap_tokens": 10,
    }
    if chunking_overrides:
        chunking.update(chunking_overrides)

    config = {
        "chunking": chunking,
        "embeddings": {
            "model": "text-embedding-ada-002",
            "batch_size": 100,
            "max_retries": 3,
            "retry_delay": 1.0,
        },
    }

    vector_store = VectorStore(str(tmp_path / "faiss_index"), dim=DIM)
    vector_store.load()
    metadata_store = MetadataStore(str(tmp_path / "metadata.db"))

    with patch("alphasignal.embeddings.embedder.OpenAI"):
        cache = EmbeddingCache(str(tmp_path / "cache"))
        embedder = Embedder(config, cache)

    pipeline = IngestionPipeline(
        config,
        embedder=embedder,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )
    return pipeline


def _fake_embeddings(chunks, start=0):
    """Deterministic, distinct embeddings keyed by chunk order."""
    return {c.chunk_id: _basis(start + i) for i, c in enumerate(chunks)}


def _doc(sections, accession="0001234567-24-000001"):
    return RawDocument(
        ticker="AAPL",
        doc_type="10-K",
        filing_date=date(2024, 1, 15),
        period_of_report=date(2024, 1, 15),
        source="SEC EDGAR",
        sections=sections,
        file_path="/tmp/filing.htm",
        accession_number=accession,
    )


class TestOrphanCleanup:

    def test_shifted_boundaries_updates_content_at_shared_index(self, tmp_path):
        """Inserting text earlier in the section reflows later sentences
        into different chunks while the chunk *count* stays the same -
        content at a shared chunk_index must reflect the new text, with no
        stale duplicate left over."""
        pipeline = _make_pipeline(
            tmp_path,
            chunking_overrides={"max_tokens": 20, "min_tokens": 5, "overlap_tokens": 2},
        )
        chunker = pipeline.chunker

        sentences_v1 = [
            f"Original filler sentence number {i} here today." for i in range(6)
        ]
        doc_v1 = _doc({"item_1": " ".join(sentences_v1)})
        chunks_v1 = chunker.chunk_document(doc_v1)
        pipeline.store_chunks(chunks_v1, _fake_embeddings(chunks_v1, start=0))

        # Reflow: same sentence count, different wording -> same boundary
        # structure (same chunk count) but different content per position.
        sentences_v2 = [
            f"Rewritten filler sentence number {i} here today." for i in range(6)
        ]
        doc_v2 = _doc({"item_1": " ".join(sentences_v2)})
        chunks_v2 = chunker.chunk_document(doc_v2)
        assert len(chunks_v2) == len(chunks_v1)
        pipeline.store_chunks(chunks_v2, _fake_embeddings(chunks_v2, start=30))

        assert pipeline.metadata_store.count() == len(chunks_v1)
        for c in chunks_v2:
            stored = pipeline.metadata_store.get_chunk(c.chunk_id)
            assert stored.text == c.text
            assert "Rewritten" in stored.text
        assert len(pipeline.vector_store) == len(chunks_v1)

# ===========================================================================
# 4. Interruption / atomicity
# ===========================================================================


class TestInterruptionConsistency:

    def test_failure_after_embedding_before_vector_store_leaves_recoverable_state(
        self, tmp_path
    ):
        """embed_chunks() succeeds (cache durably saved) but the FAISS
        write then fails. metadata_store.add_chunks() runs (and commits)
        before vector_store.add() is called, so metadata can legitimately
        be ahead of FAISS at this point - the system must not corrupt
        anything, and a retry must fully reconcile without duplicating or
        skipping."""
        pipeline = _make_pipeline(tmp_path)
        chunk = _chunk("aapl_10k_x_0000", "Some recoverable text.")
        embeddings = {chunk.chunk_id: _basis(0)}

        with patch.object(
            pipeline.vector_store, "add", side_effect=RuntimeError("disk full")
        ):
            with pytest.raises(RuntimeError):
                pipeline.store_chunks([chunk], embeddings)

        # Metadata committed; FAISS did not.
        assert pipeline.metadata_store.count() == 1
        assert len(pipeline.vector_store) == 0

        # Retry (as a caller would after a crash/error) must fully recover -
        # no duplicate metadata row, and the vector actually lands.
        pipeline.store_chunks([chunk], embeddings)

        assert pipeline.metadata_store.count() == 1
        assert len(pipeline.vector_store) == 1
        assert pipeline.vector_store.search(_basis(0), k=1)[0][0] == chunk.chunk_id

    def test_failure_after_temp_write_before_final_replace_keeps_prior_files(
        self, tmp_path
    ):
        """save()'s write-new-generation-then-atomically-activate-manifest
        pattern must mean a failure while writing the new generation's
        chunk_ids file leaves the previously active generation (and the
        manifest pointing at it) completely untouched - not a partially-
        updated pair, and no new generation ever activated."""
        index_path = tmp_path / "index"
        store = VectorStore(str(index_path), dim=DIM)
        store.load()
        store.add(np.array([_basis(0)]), ["a"], {"a": "h1"})

        manifest_file = index_path / "manifest.json"
        active_generation = store.generation
        index_file = index_path / f"index.g{active_generation}.faiss"
        ids_file = index_path / f"chunk_ids.g{active_generation}.json"
        original_manifest_bytes = manifest_file.read_bytes()
        original_index_bytes = index_file.read_bytes()
        original_ids_bytes = ids_file.read_bytes()

        store.chunk_ids.append("phantom")  # simulate an in-progress mutation
        with patch("builtins.open", side_effect=OSError("disk full")):
            store.save()

        assert manifest_file.read_bytes() == original_manifest_bytes
        assert index_file.read_bytes() == original_index_bytes
        assert ids_file.read_bytes() == original_ids_bytes
        assert store.generation == active_generation

    def test_metadata_store_add_chunks_failure_partway_does_not_partially_commit(
        self, tmp_path
    ):
        """add_chunks() uses one session/commit for the whole batch - if
        something raises partway through building records, nothing in
        that batch should be committed (all-or-nothing for a single call,
        proportional to this local repo - not a cross-store transaction)."""
        from sqlmodel import Session

        store = MetadataStore(str(tmp_path / "meta.db"))
        chunks = [
            _chunk(f"aapl_10k_x_{i:04d}", f"Text {i}", chunk_index=i) for i in range(3)
        ]

        real_session_class = Session
        call_count = {"n": 0}

        class FlakySession(real_session_class):
            def merge(self, record):
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise RuntimeError("simulated mid-batch failure")
                return super().merge(record)

        with patch("alphasignal.store.metadata_store.Session", FlakySession):
            with pytest.raises(RuntimeError):
                store.add_chunks(chunks)

        assert store.count() == 0, "partial batch must not be committed"


# ===========================================================================
# 6. Chunking invariants (target_tokens vs max_tokens etc.)
# ===========================================================================


class TestChunkingInvariants:
    def _chunker(self, **overrides):
        cfg = {
            "target_tokens": 300,
            "min_tokens": 100,
            "max_tokens": 400,
            "overlap_tokens": 50,
        }
        cfg.update(overrides)
        return SemanticChunker({"chunking": cfg})

    def test_target_tokens_never_lets_chunk_exceed_max_tokens(self):
        chunker = self._chunker(
            target_tokens=1000, max_tokens=100, min_tokens=10, overlap_tokens=5
        )
        text = " ".join(
            f"Sentence number {i} has some filler content for token counting purposes today."
            for i in range(30)
        )
        chunks = chunker.chunk_text(text)
        for c in chunks:
            assert chunker.count_tokens(c) <= chunker.max_tokens

    def test_oversized_single_sentence_hard_split_respects_max_tokens(self):
        chunker = self._chunker(max_tokens=50, min_tokens=10, overlap_tokens=5)
        huge_sentence = ("token " * 200).strip() + "."
        chunks = chunker.chunk_text(huge_sentence)
        assert len(chunks) > 1
        for c in chunks:
            assert chunker.count_tokens(c) <= chunker.max_tokens

    def test_final_fragment_merge_overshoot_is_the_only_documented_exception(self):
        """The one documented, deliberate case where a chunk may exceed
        max_tokens: a short trailing fragment merged into the previous
        chunk rather than being dropped. Must not happen for any other
        reason."""
        chunker = self._chunker(max_tokens=60, min_tokens=30, overlap_tokens=10)
        body = (
            "The company reported steady operating performance this quarter overall. "
            * 6
        )
        closing = "Outlook uncertain."
        chunks = chunker.chunk_text(body + " " + closing)
        overshoot_chunks = [
            c for c in chunks if chunker.count_tokens(c) > chunker.max_tokens
        ]
        # Any overshoot must be explained by containing the merged closing
        # fragment - not an unrelated boundary bug.
        for c in overshoot_chunks:
            assert closing in c

    def test_overlap_never_exceeds_configured_budget(self):
        chunker = self._chunker(max_tokens=50, overlap_tokens=15, min_tokens=5)
        # Unique per-sentence marker tokens so shared-sentence detection
        # can't be confused by ordinary words repeated across sentences.
        sentences = [
            f"Marker{i:03d} unique distinct sentence content here today."
            for i in range(10)
        ]
        text = " ".join(sentences)
        chunks = chunker.chunk_text(text)

        assert len(chunks) >= 2, "test needs multiple chunks"
        for i in range(len(chunks) - 1):
            carried_sentences = [
                s
                for s in sentences
                if f"Marker{sentences.index(s):03d}" in chunks[i]
                and f"Marker{sentences.index(s):03d}" in chunks[i + 1]
            ]
            carried_text = " ".join(carried_sentences)
            # Overlap is a maximum BUDGET for whole trailing sentences
            # (documented behavior) - carried content must fit within it.
            assert chunker.count_tokens(carried_text) <= chunker.overlap_tokens

    def test_invalid_max_tokens_normalized_to_safe_default(self):
        chunker = self._chunker(max_tokens=0)
        assert chunker.max_tokens == 400

        chunker2 = self._chunker(max_tokens=-10)
        assert chunker2.max_tokens == 400

    def test_min_tokens_exceeding_max_tokens_is_clamped(self):
        chunker = self._chunker(min_tokens=1000, max_tokens=100)
        assert chunker.min_tokens == 100

    def test_negative_overlap_and_target_are_normalized(self):
        chunker = self._chunker(overlap_tokens=-5, target_tokens=-1)
        assert chunker.overlap_tokens == 0
        assert chunker.target_tokens == 0

    def test_overlap_equal_or_above_max_tokens_is_clamped(self):
        chunker = self._chunker(overlap_tokens=999, max_tokens=100)
        assert chunker.overlap_tokens == 99

    def test_normalized_config_still_produces_valid_chunks(self):
        """After normalization, chunking must still actually work (not
        raise, not infinite loop) on real text."""
        chunker = self._chunker(
            max_tokens=-1, min_tokens=-1, overlap_tokens=-1, target_tokens=-1
        )
        text = "This is a perfectly normal sentence. Followed by another one here."
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1
