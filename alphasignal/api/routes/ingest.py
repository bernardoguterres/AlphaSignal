"""Ingestion endpoint for AlphaSignal API."""

import logging
import time

from fastapi import APIRouter, Depends, HTTPException

from alphasignal.api.dependencies import (
    get_config,
    get_metrics_collector,
    get_pipeline,
    get_retriever,
    validate_ticker_in_config,
)
from alphasignal.api.schemas import (
    BatchIngestRequest,
    BatchIngestResponse,
    IngestRequest,
    IngestResponse,
)
from alphasignal.ingestion.pipeline import IngestionPipeline, IngestResult
from alphasignal.ingestion.recovery import pending_batch_path
from alphasignal.monitoring.metrics import MetricsCollector
from alphasignal.retrieval.retriever import HybridRetriever

router = APIRouter()
logger = logging.getLogger(__name__)


def _status(result: IngestResult) -> str:
    """An outage of every source used to be reported as "completed"."""
    if not result.failures:
        return "completed"
    return "partial" if result.chunks_created else "failed"


@router.post("/batch", response_model=BatchIngestResponse)
def ingest_batch(
    body: BatchIngestRequest,
    pipeline: IngestionPipeline = Depends(get_pipeline),
    retriever: HybridRetriever = Depends(get_retriever),
    metrics_collector: MetricsCollector = Depends(get_metrics_collector),
    config: dict = Depends(get_config),
) -> BatchIngestResponse:
    """Ingest multiple tickers in sequence.

    Args:
        body: Batch ingest request with list of tickers
        pipeline: Ingestion pipeline instance
        retriever: Hybrid retriever instance
        metrics_collector: Metrics collector instance
        config: Configuration dictionary

    Returns:
        BatchIngestResponse with results for each ticker
    """
    start_time = time.time()

    logger.info(f"Starting batch ingestion for {len(body.tickers)} tickers")

    results = []
    # Audit finding: ingest had no ticker allowlist check at all, unlike
    # /sentiment/{ticker} - anyone could trigger ingestion (real EDGAR/news
    # fetches + OpenAI embedding spend) for an arbitrary ticker string
    # (2026-07-14). A single invalid ticker in a batch is recorded as
    # "failed" rather than aborting the rest of the batch.
    valid_tickers = config.get("tickers", [])

    # Process each ticker sequentially to avoid rate limits
    for ticker in body.tickers:
        ticker = ticker.upper()
        ticker_start = time.time()

        if ticker not in valid_tickers:
            logger.warning(f"Rejecting batch ingest for unknown ticker {ticker}")
            results.append(
                IngestResponse(
                    ticker=ticker,
                    status="failed",
                    chunks_created=0,
                    chunks_stored=0,
                    latency_ms=int((time.time() - ticker_start) * 1000),
                )
            )
            continue

        try:
            logger.info(f"Batch ingesting {ticker}...")

            # Run full ingestion
            result = pipeline.full_ingest(ticker)

            ticker_latency = int((time.time() - ticker_start) * 1000)
            metrics_collector.record_ingest(ticker_latency)

            results.append(
                IngestResponse(
                    ticker=ticker,
                    status=_status(result),
                    chunks_created=result.chunks_created,
                    chunks_stored=result.chunks_stored,
                    latency_ms=ticker_latency,
                    failures=result.failures,
                )
            )

        except Exception as e:
            logger.error(f"Error batch ingesting {ticker}: {e}", exc_info=True)
            metrics_collector.record_error()

            ticker_latency = int((time.time() - ticker_start) * 1000)

            results.append(
                IngestResponse(
                    ticker=ticker,
                    status="failed",
                    chunks_created=0,
                    chunks_stored=0,
                    latency_ms=ticker_latency,
                )
            )

    # Rebuild BM25 index once after all ingestions
    logger.info("Rebuilding BM25 index after batch ingestion...")
    retriever.build_bm25_index()

    total_latency_ms = int((time.time() - start_time) * 1000)

    logger.info(
        f"Batch ingestion complete: "
        f"{len(results)} tickers processed in {total_latency_ms}ms"
    )

    return BatchIngestResponse(results=results, total_latency_ms=total_latency_ms)


@router.post("/{ticker}", response_model=IngestResponse)
def ingest(
    ticker: str,
    body: IngestRequest | None = None,
    pipeline: IngestionPipeline = Depends(get_pipeline),
    retriever: HybridRetriever = Depends(get_retriever),
    metrics_collector: MetricsCollector = Depends(get_metrics_collector),
    config: dict = Depends(get_config),
) -> IngestResponse:
    """Trigger full ingestion pipeline: ingest → chunk → embed → store.

    Args:
        ticker: Stock ticker symbol
        body: Optional IngestRequest with filing parameters
        pipeline: Ingestion pipeline instance
        retriever: Hybrid retriever instance
        metrics_collector: Metrics collector instance
        config: Configuration dictionary

    Returns:
        IngestResponse with ingestion and storage results
    """
    start_time = time.time()

    # Audit finding: no ticker allowlist check existed here, unlike
    # /sentiment/{ticker} - an arbitrary ticker string could trigger real
    # EDGAR/news fetches and OpenAI embedding spend (2026-07-14).
    ticker = validate_ticker_in_config(ticker, config)

    try:
        logger.info(f"Starting ingestion for {ticker}")

        # Run full ingestion pipeline, honoring per-request filing overrides if provided
        filing_types = body.filing_types if body else None
        years_back = body.years_back if body else None
        result = pipeline.full_ingest(
            ticker,
            filing_types=filing_types,
            years_back=years_back,
            include_news=body.include_news if body else True,
        )

        # Rebuild BM25 index after ingestion
        logger.info("Rebuilding BM25 index after ingestion...")
        retriever.build_bm25_index()

        latency_ms = int((time.time() - start_time) * 1000)
        metrics_collector.record_ingest(latency_ms)

        logger.info(
            f"Ingestion complete for {ticker}: "
            f"{result.chunks_created} chunks, {latency_ms}ms"
        )

        return IngestResponse(
            ticker=ticker,
            status=_status(result),
            chunks_created=result.chunks_created,
            chunks_stored=result.chunks_stored,
            latency_ms=latency_ms,
            failures=result.failures,
        )

    except Exception as e:
        logger.error(f"Error ingesting ticker {ticker}: {e}", exc_info=True)
        metrics_collector.record_error()

        # A pending publication can have committed SQLite even though the
        # vector update failed. The sparse index should use that SQLite text.
        if pending_batch_path(pipeline.vector_store).exists():
            try:
                retriever.build_bm25_index()
            except Exception:
                logger.exception("Could not rebuild BM25 after failed ingestion")

        latency_ms = int((time.time() - start_time) * 1000)

        return IngestResponse(
            ticker=ticker,
            status="failed",
            chunks_created=0,
            chunks_stored=0,
            latency_ms=latency_ms,
        )
