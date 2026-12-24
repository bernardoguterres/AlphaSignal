"""Ingestion pipeline orchestration."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from alphasignal.embeddings.cache import EmbeddingCache
from alphasignal.embeddings.embedder import Embedder
from alphasignal.ingestion import Chunk, RawArticle, RawDocument
from alphasignal.ingestion.chunker import SemanticChunker, source_of
from alphasignal.ingestion.edgar import EDGARIngester
from alphasignal.ingestion.news import NewsIngester
from alphasignal.store.metadata_store import MetadataStore
from alphasignal.store.vector_store import VectorStore

from .recovery import (
    get_orphan_hashes,
    pending_batch_path,
    recover_orphan_cleanup,
    recover_vector_batch,
    stage_orphan_cleanup,
    stage_vector_batch,
)

logger = logging.getLogger(__name__)


def _deduplicate_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Keep the last chunk for each ID, matching SQLite's upsert semantics."""
    return list({chunk.chunk_id: chunk for chunk in chunks}.values())


@dataclass
class IngestResult:
    """Result of full ingestion pipeline."""

    ticker: str
    chunks_created: int
    chunks_embedded: int
    chunks_stored: int
    # Sources that could not be read, one line each. Empty means every source
    # answered, even if it had nothing new.
    failures: list[str] = field(default_factory=list)


class IngestionPipeline:
    """Orchestrates the full ingestion pipeline."""

    def __init__(
        self,
        config: dict,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        metadata_store: MetadataStore | None = None,
    ):
        """Initialize ingestion pipeline.

        Args:
            config: Configuration dictionary
            embedder: Shared Embedder instance. If omitted, a new one is
                built from config (standalone/script usage). When run behind
                the API, pass the same instance used by HybridRetriever so
                the embedding cache is shared.
            vector_store: Shared VectorStore instance. If omitted, a new one
                is built from config. When run behind the API, pass the same
                instance used by HybridRetriever so newly ingested vectors
                are immediately visible to /query without a process restart.
            metadata_store: Shared MetadataStore instance. If omitted, a new
                one is built from config.
        """
        self.config = config

        # Set up data directories
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

        # Initialize EDGAR ingester
        self.edgar_ingester = EDGARIngester(
            config=config, download_dir=str(self.data_dir / "edgar_raw")
        )

        # Initialize news ingester
        self.news_ingester = NewsIngester(config=config)

        # Initialize semantic chunker
        self.chunker = SemanticChunker(config=config)

        storage_config = config.get("storage", {})

        # Initialize embedding cache and embedder (unless shared instance provided)
        if embedder is not None:
            self.embedder = embedder
        else:
            cache_path = storage_config.get(
                "embeddings_cache_path", "data/embeddings_cache"
            )
            self.embedding_cache = EmbeddingCache(f"{cache_path}/cache.npy")
            self.embedder = Embedder(config=config, cache=self.embedding_cache)

        # Initialize metadata store (unless shared instance provided)
        if metadata_store is not None:
            self.metadata_store = metadata_store
        else:
            db_path = storage_config.get("sqlite_db_path", "data/metadata.db")
            self.metadata_store = MetadataStore(db_path)

        # Initialize vector store (unless shared instance provided)
        if vector_store is not None:
            self.vector_store = vector_store
        else:
            index_path = storage_config.get("faiss_index_path", "data/faiss_index")
            self.vector_store = VectorStore(index_path)
            self.vector_store.load()

    def ingest_ticker_edgar(
        self,
        ticker: str,
        filing_types: list[str] | None = None,
        years_back: int | None = None,
        failures: list[str] | None = None,
    ) -> list[RawDocument]:
        """Ingest SEC EDGAR filings for a ticker.

        Args:
            ticker: Stock ticker symbol
            filing_types: Filing types to fetch. Defaults to config value.
            years_back: Years of historical filings to fetch. Defaults to config value.

        Returns:
            List of RawDocument objects
        """
        logger.info(f"Starting EDGAR ingestion for {ticker}")

        # Get filing parameters from config, unless overridden by caller
        edgar_config = self.config.get("ingestion", {}).get("edgar", {})
        if filing_types is None:
            filing_types = edgar_config.get("filing_types", ["10-K", "10-Q"])
        if years_back is None:
            years_back = edgar_config.get("years_back", 2)

        # Fetch filings
        raw_docs = self.edgar_ingester.fetch_filings(
            ticker=ticker,
            filing_types=filing_types,
            years_back=years_back,
            failures=failures,
        )

        logger.info(
            f"Completed EDGAR ingestion for {ticker}: {len(raw_docs)} documents"
        )

        return raw_docs

    def ingest_ticker_news(
        self, ticker: str, failures: list[str] | None = None
    ) -> list[RawArticle]:
        """Ingest financial news articles for a ticker.

        Args:
            ticker: Stock ticker symbol

        Returns:
            List of RawArticle objects
        """
        logger.info(f"Starting news ingestion for {ticker}")

        # Fetch articles
        articles = self.news_ingester.fetch_articles(ticker, failures=failures)

        logger.info(f"Completed news ingestion for {ticker}: {len(articles)} articles")

        return articles

    def ingest_ticker(
        self,
        ticker: str,
        filing_types: list[str] | None = None,
        years_back: int | None = None,
        include_news: bool = True,
        failures: list[str] | None = None,
    ) -> tuple[list[RawDocument], list[RawArticle]]:
        """Ingest both SEC filings and news articles for a ticker.

        Args:
            ticker: Stock ticker symbol
            filing_types: Filing types to fetch. Defaults to config value.
            years_back: Years of historical filings to fetch. Defaults to config value.
            include_news: Also fetch current news (default). False re-ingests
                filings only, leaving the news in the corpus as it is.
            failures: Receives one line per source that could not be read

        Returns:
            Tuple of (raw_documents, raw_articles)
        """
        logger.info(f"Starting full ingestion for {ticker}")

        # Ingest EDGAR filings
        raw_docs = self.ingest_ticker_edgar(
            ticker,
            filing_types=filing_types,
            years_back=years_back,
            failures=failures,
        )

        # Ingest news articles
        articles = (
            self.ingest_ticker_news(ticker, failures=failures) if include_news else []
        )

        logger.info(
            f"Completed full ingestion for {ticker}: "
            f"{len(raw_docs)} filings, {len(articles)} articles"
        )

        return raw_docs, articles

    def chunk_documents(self, docs: list[RawDocument]) -> list[Chunk]:
        """Chunk raw documents into semantic chunks.

        Args:
            docs: List of RawDocument objects

        Returns:
            List of Chunk objects
        """
        logger.info(f"Chunking {len(docs)} documents")

        all_chunks = []
        for doc in docs:
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)

        logger.info(f"Created {len(all_chunks)} chunks from {len(docs)} documents")

        return all_chunks

    def chunk_articles(self, articles: list[RawArticle]) -> list[Chunk]:
        """Chunk raw articles into semantic chunks.

        Args:
            articles: List of RawArticle objects

        Returns:
            List of Chunk objects
        """
        logger.info(f"Chunking {len(articles)} articles")

        all_chunks = []
        for article in articles:
            chunks = self.chunker.chunk_article(article)
            all_chunks.extend(chunks)

        logger.info(f"Created {len(all_chunks)} chunks from {len(articles)} articles")

        return all_chunks

    def ingest_and_chunk_ticker(
        self,
        ticker: str,
        filing_types: list[str] | None = None,
        years_back: int | None = None,
    ) -> list[Chunk]:
        """Ingest and chunk all content for a ticker.

        Args:
            ticker: Stock ticker symbol
            filing_types: Filing types to fetch. Defaults to config value.
            years_back: Years of historical filings to fetch. Defaults to config value.

        Returns:
            List of Chunk objects
        """
        logger.info(f"Starting full ingestion and chunking for {ticker}")

        # Ingest documents and articles
        raw_docs, articles = self.ingest_ticker(
            ticker, filing_types=filing_types, years_back=years_back
        )

        # Chunk documents
        doc_chunks = self.chunk_documents(raw_docs)

        # Chunk articles
        article_chunks = self.chunk_articles(articles)

        # Combine all chunks
        all_chunks = doc_chunks + article_chunks

        # Log breakdown by doc_type
        doc_type_counts = {}
        for chunk in all_chunks:
            doc_type_counts[chunk.doc_type] = doc_type_counts.get(chunk.doc_type, 0) + 1

        logger.info(
            f"Completed full ingestion and chunking for {ticker}: "
            f"{len(all_chunks)} total chunks "
            f"({', '.join(f'{dtype}: {count}' for dtype, count in doc_type_counts.items())})"
        )

        return all_chunks

    @staticmethod
    def _source_prefix(chunk_id: str) -> str:
        """Return the source-document identity portion of a chunk_id.

        chunk_id format is `{source_prefix}_{chunker_version}_{index:04d}`
        (legacy: `{source_prefix}_{index:04d}`; see chunker.chunk_id_for) -
        stripping version and index isolates "which document/article this
        came from" from "which position within it".
        """
        return source_of(chunk_id)

    def store_chunks(
        self,
        chunks: list[Chunk],
        embeddings: dict[str, np.ndarray],
        source_prefixes: set[str] | None = None,
    ):
        """Store chunks and their embeddings.

        Also cleans up orphaned chunks: if a source document's re-chunking
        run (re-ingestion, changed chunking config, or fewer/differently-
        numbered chunks from a shorter/edited document) no longer produces
        some chunk_ids that a *previous* ingestion of the same source did,
        those leftover chunk_ids are deleted from both SQLite and FAISS
        rather than lingering as stale, still-searchable orphans (audit
        finding, 2026-09-11 - no deletion path existed before this; only
        upsert/add did).

        Args:
            chunks: List of Chunk objects. The last chunk for each ID wins.
            embeddings: Dictionary mapping chunk_id → embedding
            source_prefixes: Optional explicit set of source-document
                prefixes to check for orphans, in addition to whatever
                prefixes `chunks` itself implies. Needed for a document/
                article that now yields ZERO chunks (e.g. all sections
                emptied out) - store_chunks can't derive that source's
                prefix from `chunks` alone since nothing of it is present,
                so callers that know the full set of sources considered
                this run (full_ingest, ingest_historical_filings) pass it
                explicitly. Without this, a source going fully empty would
                leave 100% of its previous chunks as permanent orphans.
        """
        # Serialize ownership checks and mutations across the SQLite and
        # vector write paths. Model and network work happens before this lock.
        with self.vector_store.writer():
            recover_vector_batch(self.vector_store, self.metadata_store)
            recover_orphan_cleanup(self.vector_store, self.metadata_store)
            self._store_chunks(chunks, embeddings, source_prefixes)

    def _store_chunks(self, chunks, embeddings, source_prefixes):
        chunks = _deduplicate_chunks(chunks)
        new_chunk_ids = {chunk.chunk_id for chunk in chunks}

        # Orphan detection: for every source document considered this run,
        # find chunk_ids previously stored under that same source that this
        # run did NOT reproduce. Computed against pre-write state, before
        # any new records are stored, so a crash here can't have been
        # caused by (or corrupt) the write itself.
        #
        # Exact-match lookup (by the persisted source_id column) is
        # preferred wherever a source_id is known - `source_prefixes` from
        # callers and `chunk.source_id` are both real source_id values (see
        # SemanticChunker.document_source_prefix/article_source_prefix),
        # never ambiguous string prefixes. Only chunks lacking a source_id
        # entirely (constructed directly, not via SemanticChunker - e.g.
        # some tests) fall back to the escaped chunk_id-prefix LIKE lookup.
        exact_source_ids = set(source_prefixes) if source_prefixes else set()
        exact_source_ids |= {c.source_id for c in chunks if c.source_id}
        fallback_prefixes = {
            self._source_prefix(c.chunk_id) for c in chunks if not c.source_id
        }

        orphans: set[str] = set()
        for source_id in exact_source_ids:
            existing = self.metadata_store.get_chunk_ids_by_source_id(source_id)
            orphans.update(cid for cid in existing if cid not in new_chunk_ids)
        for prefix in fallback_prefixes:
            existing = self.metadata_store.get_chunk_ids_with_prefix(prefix)
            orphans.update(cid for cid in existing if cid not in new_chunk_ids)

        if not chunks and not orphans:
            return

        if chunks:
            # Prepare embeddings for vector store
            chunk_ids = [chunk.chunk_id for chunk in chunks]
            embeddings_array = np.array([embeddings[cid] for cid in chunk_ids])
            content_hashes = {chunk.chunk_id: chunk.content_hash for chunk in chunks}

            # Store embeddings - content_hashes lets the vector store tell
            # an unchanged re-ingestion (skip) from a content change under
            # the same chunk_id (replace the stale vector) apart from a
            # brand new chunk_id.
            replacement_id = stage_vector_batch(
                self.vector_store,
                chunk_ids,
                content_hashes,
                embeddings_array,
                orphan_hashes=(
                    get_orphan_hashes(self.metadata_store, orphans) if orphans else None
                ),
            )
            if replacement_id:
                # Only a committed replacement can retire the preceding
                # chunks. Use the same replay path during ingest and restart.
                self.metadata_store.add_chunks(chunks, replacement_id=replacement_id)
                recovered = recover_vector_batch(self.vector_store, self.metadata_store)
                if recovered != len(chunk_ids):
                    raise RuntimeError("Could not publish replacement; retry ingestion")
            else:
                self.metadata_store.add_chunks(chunks)
                if not self.vector_store.add(
                    embeddings_array, chunk_ids, content_hashes
                ):
                    raise RuntimeError("Could not publish vectors; retry ingestion")
                pending_batch_path(self.vector_store).unlink()

        # A source becoming empty has no replacement transaction to commit.
        elif orphans:
            stage_orphan_cleanup(self.vector_store, self.metadata_store, orphans)
            recover_orphan_cleanup(self.vector_store, self.metadata_store)

        logger.info(f"Stored {len(chunks)} chunks")

    def full_ingest(
        self,
        ticker: str,
        filing_types: list[str] | None = None,
        years_back: int | None = None,
        include_news: bool = True,
    ) -> IngestResult:
        """Run complete ingestion pipeline: ingest → chunk → embed → store.

        Args:
            ticker: Stock ticker symbol
            filing_types: Filing types to fetch. Defaults to config value.
            years_back: Years of historical filings to fetch. Defaults to config value.
            include_news: Also fetch current news (default True).

        Returns:
            IngestResult with counts
        """
        logger.info(f"Starting full ingestion pipeline for {ticker}")

        # Ingest (kept as separate raw_docs/articles, not just the final
        # chunk list, so source_prefixes below can be computed even for a
        # document/article that yields zero chunks this run)
        failures: list[str] = []
        raw_docs, articles = self.ingest_ticker(
            ticker,
            filing_types=filing_types,
            years_back=years_back,
            include_news=include_news,
            failures=failures,
        )
        doc_chunks = self.chunk_documents(raw_docs)
        article_chunks = self.chunk_articles(articles)
        chunks = _deduplicate_chunks(doc_chunks + article_chunks)

        source_prefixes = {self.chunker.document_source_prefix(d) for d in raw_docs} | {
            self.chunker.article_source_prefix(a) for a in articles
        }

        # Embed
        embeddings = self.embedder.embed_chunks(chunks)

        # Store
        self.store_chunks(chunks, embeddings, source_prefixes=source_prefixes)

        logger.info(
            f"Completed full ingestion pipeline for {ticker}: "
            f"{len(chunks)} chunks, {len(embeddings)} embeddings"
        )

        return IngestResult(
            ticker=ticker,
            chunks_created=len(chunks),
            chunks_embedded=len(embeddings),
            chunks_stored=len(chunks),
            failures=failures,
        )

    def ingest_historical_filings(
        self,
        ticker: str,
        after: str,
        before: str,
        filing_types: list[str] | None = None,
    ) -> IngestResult:
        """Backfill SEC filings for an explicit historical window (e.g. a
        pre-COVID period like 2015-01-01 to 2019-12-31).

        EDGAR-only, deliberately - unlike full_ingest(), this does not touch
        news. RSS feeds (NewsIngester's only source) have no historical
        query capability at all; calling ingest_ticker_news() here would
        just refetch today's feed again, redundant with a regular
        full_ingest() run and not actually historical.

        Safe to call repeatedly / on overlapping windows: the embedding
        cache, MetadataStore (upsert via session.merge()), and VectorStore
        are all idempotent on chunk_id + content_hash, so re-processing an
        already-ingested, unchanged filing costs nothing extra - no wasted
        OpenAI calls, no duplicate vectors. chunk_id itself only encodes
        *source position* (doc + section + index), not content - a filing
        that was amended between backfill runs is detected via
        content_hash and re-embedded/replaced, not silently skipped.

        Args:
            ticker: Stock ticker symbol
            after: Absolute start date (YYYY-MM-DD)
            before: Absolute end date (YYYY-MM-DD)
            filing_types: Filing types to fetch. Defaults to config value.

        Returns:
            IngestResult with counts
        """
        logger.info(
            f"Starting historical filings backfill for {ticker}: {after} to {before}"
        )

        edgar_config = self.config.get("ingestion", {}).get("edgar", {})
        if filing_types is None:
            filing_types = edgar_config.get("filing_types", ["10-K", "10-Q"])

        failures: list[str] = []
        raw_docs = self.edgar_ingester.fetch_filings(
            ticker=ticker,
            filing_types=filing_types,
            after=after,
            before=before,
            failures=failures,
        )

        chunks = _deduplicate_chunks(self.chunk_documents(raw_docs))
        source_prefixes = {self.chunker.document_source_prefix(d) for d in raw_docs}
        embeddings = self.embedder.embed_chunks(chunks)
        self.store_chunks(chunks, embeddings, source_prefixes=source_prefixes)

        logger.info(
            f"Completed historical filings backfill for {ticker}: "
            f"{len(chunks)} chunks, {len(embeddings)} embeddings"
        )

        return IngestResult(
            ticker=ticker,
            chunks_created=len(chunks),
            chunks_embedded=len(embeddings),
            chunks_stored=len(chunks),
            failures=failures,
        )
