"""Shared bootstrap helpers for standalone scripts."""

import logging
from pathlib import Path
from zipfile import BadZipFile

import yaml

from alphasignal.embeddings.cache import EmbeddingCache
from alphasignal.embeddings.embedder import Embedder
from alphasignal.ingestion.recovery import recover_orphan_cleanup, recover_vector_batch
from alphasignal.store.metadata_store import MetadataStore
from alphasignal.store.vector_store import VectorStore


def load_config(project_root: Path) -> dict:
    """Load config.yaml from the project root.

    Args:
        project_root: Path to the AlphaSignal project root

    Returns:
        Parsed configuration dictionary
    """
    config_path = project_root / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_storage_components(
    config: dict,
    *,
    recover_pending: bool = False,
) -> tuple[VectorStore, MetadataStore, Embedder]:
    """Build the vector store, metadata store, and embedder for a standalone script.

    Args:
        config: Configuration dictionary
        recover_pending: Replay unfinished vector upserts and orphan cleanup.

    Returns:
        Tuple of (vector_store, metadata_store, embedder)
    """
    storage_config = config.get("storage", {})
    Path("data").mkdir(exist_ok=True)

    vector_store = VectorStore(
        storage_config.get("faiss_index_path", "data/faiss_index"), dim=1536
    )
    vector_store.load()

    metadata_store = MetadataStore(
        storage_config.get("sqlite_db_path", "data/metadata.db")
    )

    if recover_pending:
        try:
            recover_vector_batch(vector_store, metadata_store)
            recover_orphan_cleanup(vector_store, metadata_store)
        except (OSError, ValueError, RuntimeError, KeyError, EOFError, BadZipFile):
            logging.getLogger(__name__).exception(
                "Pending ingestion recovery failed; the batch is retained for retry"
            )

    embedding_cache = EmbeddingCache(
        f"{storage_config.get('embeddings_cache_path', 'data/embeddings_cache')}/cache.npy"
    )
    embedder = Embedder(config, embedding_cache)

    return vector_store, metadata_store, embedder


def report_failures(corpus_stats: dict) -> int:
    """Print what could not be ingested. Returns the exit code for a scheduler."""
    lines = []
    for ticker, stats in corpus_stats["tickers"].items():
        problems = [stats["error"]] if "error" in stats else stats["failures"]
        lines += [f"  - {ticker}: {problem}" for problem in problems]
    if lines:
        print("INCOMPLETE - these sources could not be read:")
        print("\n".join(lines))
    return 1 if lines else 0
