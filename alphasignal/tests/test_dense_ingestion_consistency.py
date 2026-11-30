"""Public query coverage for dense scores during same-ID publication."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from alphasignal.generation import GenerationResult
from alphasignal.ingestion import Chunk
from alphasignal.tests import test_api

client = test_api.client


@pytest.mark.parametrize(
    "case",
    [
        "hydrate",
        "zero",
        "faiss",
        "period",
        "table",
        "sparse",
        "stale_sparse",
        "date",
        "ticker",
    ],
)
def test_query_keeps_only_current_dense_and_sparse_evidence(client, monkeypatch, case):
    monkeypatch.delenv("ALPHASIGNAL_API_KEY", raising=False)
    state = client.app.state.app_state
    pipeline, retriever = state.pipeline, state.retriever
    scoped = case in {"period", "table"}
    retriever.table_lane = case == "table"
    if scoped:
        retriever.dense_candidates = (
            1  # The amended candidate can only enter via its lane.
        )
    question = "Explain capacity FY2025" if scoped else "Explain capacity"
    if case in {"sparse", "stale_sparse"}:
        question = "turbine"

    own_period = date(2025, 12, 31)
    old_text = (
        "Original turbine production expanded."
        if case == "stale_sparse"
        else "Original filament production expanded."
    )
    amended_text = "Revised turbine production contracted."
    if case == "table":
        old_text = f"Columns: Year Ended December 31, 2025\n{old_text}"
        amended_text = f"Columns: Year Ended December 31, 2025\n{amended_text}"
    old = Chunk(
        chunk_id="original_0000",
        ticker="AAPL",
        text=old_text,
        token_count=8,
        doc_type="10-K",
        source="Original archive",
        section="item_8_table" if case == "table" else "item_7",
        date=date(2026, 2, 1),
        url=None,
        chunk_index=0,
        total_chunks=1,
        source_id="original",
        period_end=date(2026, 12, 31) if case == "table" else own_period,
    )
    other = replace(
        old,
        chunk_id="independent_0000",
        source_id="independent",
        text="Independent battery distribution remained flat.",
        content_hash="",
        section="item_7",
        period_end=own_period,
    )
    background = replace(
        other,
        chunk_id="background_0000",
        source_id="background",
        ticker="MSFT",
        text="Background warehouse closure.",
        content_hash="",
    )
    amended = replace(
        old,
        source="Amended archive",
        content_hash="",
        text=old.text if case in {"stale_sparse", "date", "ticker"} else amended_text,
        date=date(2026, 4, 1) if case == "date" else old.date,
        ticker="MSFT" if case == "ticker" else old.ticker,
    )

    def vec(similarity):
        out = np.zeros(1536, dtype=np.float32)
        out[:2] = [similarity, np.sqrt(1 - similarity**2)]
        return out

    similarities = {
        question: 1,
        amended_text: 0,
        background.text: 0,
        old.text: 0.4 if scoped or case in {"zero", "stale_sparse"} else 1,
        other.text: 0.8,
    }
    pipeline.embedder.client.embeddings.create.side_effect = lambda **kwargs: (
        SimpleNamespace(
            data=[
                SimpleNamespace(embedding=vec(similarities[text]))
                for text in kwargs["input"]
            ]
        )
    )

    def publish(chunks):
        pipeline.store_chunks(chunks, pipeline.embedder.embed_chunks(chunks))

    publish([other, background, old])

    def query():
        request = {"query": question, "ticker_filter": "AAPL", "top_k": 2}
        if case == "date":
            request.update(date_from="2026-02-01", date_to="2026-02-28")
        response = client.post("/query/", json=request)
        assert response.status_code == 200, response.text
        return response.json()

    with (
        patch.object(
            state.reranker, "rerank", side_effect=lambda query, chunks, **kw: chunks
        ) as rerank,
        patch.object(
            state.generator,
            "generate",
            side_effect=lambda query, chunks: GenerationResult(
                "synthetic", chunks, 0, 0, "stub"
            ),
        ),
        ThreadPoolExecutor(max_workers=1) as writer,
    ):
        assert {c["excerpt"] for c in query()["citations"]} == {old.text, other.text}
        before = {chunk.chunk_id: chunk for chunk in rerank.call_args.kwargs["chunks"]}
        if case in {"zero", "stale_sparse"}:
            assert before[old.chunk_id].dense_score == 0.0
        if case == "faiss":
            verify = retriever._exclude_stale_dense_hits

            def publish_before_verification(hits):
                # The score already exists. A writer can finish before the
                # first SQLite check without relabeling it with a new hash.
                writer.submit(publish, [amended]).result(timeout=5)
                return verify(hits)

            with patch.object(
                retriever,
                "_exclude_stale_dense_hits",
                side_effect=publish_before_verification,
            ):
                response = query()
        elif case == "sparse":
            dense_search = retriever._dense_search

            def refresh_before_sparse(*args, **kwargs):
                hits = dense_search(*args, **kwargs)
                publish([amended])
                retriever.build_bm25_index()
                return hits

            with patch.object(
                retriever, "_dense_search", side_effect=refresh_before_sparse
            ):
                response = query()
        else:
            sparse_search = retriever._sparse_search

            def publish_before_hydration(*args, **kwargs):
                hits = sparse_search(*args, **kwargs)
                if not scoped or old.chunk_id in (kwargs.get("restrict_ids") or set()):
                    publish([amended])
                return hits

            with patch.object(
                retriever, "_sparse_search", side_effect=publish_before_hydration
            ):
                response = query()

    assert pipeline.metadata_store.get_chunk(old.chunk_id) == amended
    actual = {c["chunk_id"]: c for c in response["citations"]}
    assert actual[other.chunk_id]["excerpt"] == other.text
    if case in {"sparse", "stale_sparse"}:
        assert actual[amended.chunk_id]["source"] == amended.source
        assert actual[amended.chunk_id]["excerpt"] == amended.text
        ranked = {chunk.chunk_id: chunk for chunk in rerank.call_args.kwargs["chunks"]}
        hit = ranked[amended.chunk_id]
        assert hit.dense_score == 0.0
        assert hit.sparse_score == (1.0 if case == "sparse" else 0.0)
        assert response["retrieval"]["results_from_dense"] == (
            1 if case == "sparse" else 2
        )
    else:
        assert set(actual) == {other.chunk_id}
    if case in {"hydrate", "zero", "faiss", "sparse", "date", "ticker"}:
        diagnostics = response["retrieval"]
        assert diagnostics["dense_raw_hits"] == 2
        assert diagnostics["dense_hits"] == 1
        assert diagnostics["dense_excluded_unverified"] == (
            0 if case in {"date", "ticker"} else 1
        )
