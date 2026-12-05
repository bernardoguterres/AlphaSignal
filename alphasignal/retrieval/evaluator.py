"""Retrieval evaluation module."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def validate_relevant_chunk_ids(item: dict) -> set[str]:
    """Read binary relevance judgments. An empty list denotes an unjudged query."""
    if "relevant_chunk_ids" not in item:
        raise KeyError(
            f"Golden set entry {item.get('id', item)!r} is missing "
            "'relevant_chunk_ids' - malformed retrieval golden set schema."
        )
    ids = item["relevant_chunk_ids"]
    if not isinstance(ids, list) or any(
        not isinstance(cid, str) or not cid.strip() for cid in ids
    ):
        raise ValueError(
            f"Golden set entry {item.get('id', item)!r}: relevant_chunk_ids "
            "must be a list of nonblank strings."
        )
    return set(ids)


@dataclass
class EvalResults:
    """Results from retrieval evaluation."""

    mrr: float  # Mean Reciprocal Rank
    ndcg_at_5: float  # Normalized Discounted Cumulative Gain @ 5
    ndcg_at_10: float  # NDCG @ 10
    hit_at_1: float  # Hit rate @ 1
    hit_at_3: float  # Hit rate @ 3
    hit_at_5: float  # Hit rate @ 5
    hit_at_10: float  # Hit rate @ 10
    num_queries: int  # Number of queries evaluated


class RetrievalEvaluator:
    """Evaluates retrieval quality using a golden dataset."""

    def __init__(self, golden_set_path: str, *, golden_set: list[dict] | None = None):
        """Initialize evaluator with golden set.

        Args:
            golden_set_path: Path to JSON file with golden query-chunk pairs
            golden_set: Preloaded judgments shared across a benchmark comparison

        Golden set format:
        [
            {
                "query": "What were Apple's revenue drivers in Q4?",
                "relevant_chunk_ids": ["aapl_10k_abc_0001", "aapl_10q_xyz_0005"],
                "ticker": "AAPL"
            },
            ...
        ]
        """
        self.golden_set_path = Path(golden_set_path)
        self.golden_set = self.load_golden_set() if golden_set is None else golden_set

    def load_golden_set(self) -> list[dict]:
        """Load golden set from JSON file.

        Returns:
            List of golden query-chunk pairs
        """
        if not self.golden_set_path.exists():
            logger.warning(f"Golden set not found at {self.golden_set_path}")
            return []

        with open(self.golden_set_path) as f:
            golden_set = json.load(f)

        logger.info(
            f"Loaded {len(golden_set)} golden queries from {self.golden_set_path}"
        )
        return golden_set

    def evaluate(self, retriever, top_k: int = 10, reranker=None) -> EvalResults:
        """Evaluate retrieval performance on golden set.

        Args:
            retriever: HybridRetriever instance
            top_k: Number of results to retrieve per query
            reranker: Optional CrossEncoderReranker. When provided, retrieved
                chunks are reranked before metrics are computed against them.

        Returns:
            EvalResults with computed metrics
        """
        logger.info(f"Evaluating retrieval on {len(self.golden_set)} queries")

        # Track results for each query
        reciprocal_ranks = []
        ndcg_5_scores = []
        ndcg_10_scores = []
        hit_1_scores = []
        hit_3_scores = []
        hit_5_scores = []
        hit_10_scores = []

        for item in self.golden_set:
            # Audit bug: the real committed golden set
            # (evaluation/retrieval_golden_set.json) uses "question" as the
            # field name, not "query" - evaluate() raised a raw KeyError
            # against it and this was never caught by tests, which only
            # exercised synthetic in-memory golden sets using "query"
            # (audit finding, 2026-07-14). Accept either key; fail clearly
            # if neither exists.
            if "question" in item:
                query = item["question"]
            elif "query" in item:
                query = item["query"]
            else:
                raise KeyError(
                    f"Golden set entry {item.get('id', item)!r} has neither "
                    f"'question' nor 'query' field"
                )
            relevant_chunk_ids = validate_relevant_chunk_ids(item)
            if not relevant_chunk_ids:
                # The annotation tool leaves this list empty until a query is judged.
                continue
            ticker = item.get("ticker")

            # Retrieve chunks
            retrieved_chunks = retriever.retrieve(
                query=query, ticker=ticker, top_k=top_k
            )

            # Rerank if a reranker was provided
            if reranker is not None:
                retrieved_chunks = reranker.rerank(query, retrieved_chunks, top_k=top_k)

            # Get retrieved chunk IDs in order
            retrieved_ids = [chunk.chunk_id for chunk in retrieved_chunks]

            # Compute metrics for this query
            reciprocal_ranks.append(self.compute_mrr(retrieved_ids, relevant_chunk_ids))
            ndcg_5_scores.append(
                self.compute_ndcg(retrieved_ids, relevant_chunk_ids, k=5)
            )
            ndcg_10_scores.append(
                self.compute_ndcg(retrieved_ids, relevant_chunk_ids, k=10)
            )
            hit_1_scores.append(
                self.compute_hit_at_k(retrieved_ids[:1], relevant_chunk_ids)
            )
            hit_3_scores.append(
                self.compute_hit_at_k(retrieved_ids[:3], relevant_chunk_ids)
            )
            hit_5_scores.append(
                self.compute_hit_at_k(retrieved_ids[:5], relevant_chunk_ids)
            )
            hit_10_scores.append(
                self.compute_hit_at_k(retrieved_ids[:10], relevant_chunk_ids)
            )

        # Compute mean metrics
        if not reciprocal_ranks:
            logger.warning("No annotated queries available for evaluation")
            return EvalResults(
                mrr=0.0,
                ndcg_at_5=0.0,
                ndcg_at_10=0.0,
                hit_at_1=0.0,
                hit_at_3=0.0,
                hit_at_5=0.0,
                hit_at_10=0.0,
                num_queries=0,
            )
        results = EvalResults(
            mrr=float(np.mean(reciprocal_ranks)),
            ndcg_at_5=float(np.mean(ndcg_5_scores)),
            ndcg_at_10=float(np.mean(ndcg_10_scores)),
            hit_at_1=float(np.mean(hit_1_scores)),
            hit_at_3=float(np.mean(hit_3_scores)),
            hit_at_5=float(np.mean(hit_5_scores)),
            hit_at_10=float(np.mean(hit_10_scores)),
            num_queries=len(reciprocal_ranks),
        )

        logger.info(
            f"Evaluation complete: MRR={results.mrr:.3f}, NDCG@5={results.ndcg_at_5:.3f}"
        )
        return results

    @staticmethod
    def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
        """Compute Mean Reciprocal Rank for a single query.

        Args:
            retrieved_ids: List of retrieved chunk IDs in order
            relevant_ids: Set of relevant chunk IDs

        Returns:
            Reciprocal rank (1/rank of first relevant item, or 0 if none found)
        """
        for rank, chunk_id in enumerate(retrieved_ids, start=1):
            if chunk_id in relevant_ids:
                return 1.0 / rank
        return 0.0

    @staticmethod
    def compute_ndcg(
        retrieved_ids: list[str], relevant_ids: set[str], k: int | None = None
    ) -> float:
        """Compute Normalized Discounted Cumulative Gain.

        Args:
            retrieved_ids: List of retrieved chunk IDs in order
            relevant_ids: Set of relevant chunk IDs
            k: Evaluation cutoff. Defaults to the supplied ranking length.

        Returns:
            NDCG score in [0, 1]
        """
        if k is None:
            k = len(retrieved_ids)
        if not relevant_ids or not retrieved_ids or k <= 0:
            return 0.0

        # Repeated chunks occupy their rank but earn no additional gain.
        dcg = 0.0
        credited = set()
        for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
            if chunk_id in relevant_ids and chunk_id not in credited:
                dcg += 1.0 / np.log2(rank + 1)
                credited.add(chunk_id)

        ideal_ranks = min(k, len(relevant_ids))
        idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_ranks + 1))
        return dcg / idcg

    @staticmethod
    def compute_hit_at_k(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
        """Compute Hit@k metric.

        Args:
            retrieved_ids: List of retrieved chunk IDs (top k)
            relevant_ids: Set of relevant chunk IDs

        Returns:
            1.0 if any relevant item is in top k, else 0.0
        """
        for chunk_id in retrieved_ids:
            if chunk_id in relevant_ids:
                return 1.0
        return 0.0
