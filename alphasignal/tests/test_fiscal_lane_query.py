"""Fiscal lane eligibility through /query/ with a temporary corpus."""

from dataclasses import replace
from datetime import date
from unittest.mock import patch

import numpy as np
import pytest

from alphasignal.generation import GenerationResult
from alphasignal.ingestion import Chunk

QUESTION = "Explain capacity FY2025"
FY2025 = date(2025, 12, 31)
TABLE_TEXT = "Columns: Year Ended December 31, 2025\nBasis: reported\nCash 12"


def _filing(name, text, period=FY2025, section="item_7"):
    return Chunk(
        chunk_id=f"{name}_0000",
        source_id=name,
        ticker="AAPL",
        text=text,
        token_count=len(text.split()),
        doc_type="10-K",
        period_end=period,
        date=date(period.year + 1, 2, 1),
        section=section,
        source="Synthetic archive",
        url=None,
        chunk_index=0,
        total_chunks=1,
    )


def _vector(similarity):
    vector = np.zeros(1536, dtype=np.float32)
    vector[:2] = similarity, np.sqrt(1 - similarity**2)
    return vector


@pytest.fixture
def fiscal_query(client, monkeypatch):
    state = client.app.state.app_state
    retriever = state.retriever
    retriever.table_lane = True
    retriever.dense_candidates = 1
    retriever.period_candidates = 2

    monkeypatch.setattr(
        state.pipeline.embedder, "embed_texts", lambda texts: [_vector(1)]
    )
    monkeypatch.setattr(
        state.reranker, "rerank", lambda query, chunks, **kwargs: chunks
    )
    monkeypatch.setattr(
        state.generator,
        "generate",
        lambda query, chunks: GenerationResult("synthetic", chunks, 0, 0, "stub"),
    )

    def query(top_k):
        response = client.post(
            "/query/",
            json={
                "query": QUESTION,
                "ticker_filter": "AAPL",
                "top_k": top_k,
                "include_trace": True,
            },
        )
        assert response.status_code == 200, response.text
        return response.json()

    return state.pipeline, retriever, query


def _correct_during_scoped_search(pipeline, retriever, corrected, embedding, query):
    sparse_search = retriever._sparse_search

    def correct_after_search(*args, **kwargs):
        hits = sparse_search(*args, **kwargs)
        if corrected.chunk_id in (kwargs.get("restrict_ids") or set()):
            pipeline.store_chunks([corrected], {corrected.chunk_id: embedding})
        return hits

    with patch.object(retriever, "_sparse_search", side_effect=correct_after_search):
        result = query()
    assert pipeline.metadata_store.get_chunk(corrected.chunk_id) == corrected
    return result


@pytest.mark.parametrize(
    "correction",
    [
        pytest.param({"period_end": date(2024, 12, 31)}, id="period"),
        pytest.param({"section": "item_8_table"}, id="section"),
        pytest.param({"doc_type": "news"}, id="doc-type"),
        pytest.param({"ticker": "MSFT"}, id="ticker"),
    ],
)
def test_query_rechecks_scoped_prose_after_metadata_correction(
    fiscal_query, correction
):
    pipeline, retriever, query = fiscal_query
    filing = _filing("filament", "Filament production expanded.")
    other = _filing("battery", "Battery distribution remained flat.")
    vectors = {filing.chunk_id: _vector(0.3), other.chunk_id: _vector(0.8)}
    pipeline.store_chunks([filing, other], vectors)
    assert set(query(top_k=2)["trace"]["period_scoped"]) == {
        filing.chunk_id,
        other.chunk_id,
    }

    result = _correct_during_scoped_search(
        pipeline,
        retriever,
        replace(filing, **correction),
        vectors[filing.chunk_id],
        lambda: query(top_k=2),
    )

    assert result["trace"]["period_scoped"] == [other.chunk_id]
    assert [citation["excerpt"] for citation in result["citations"]] == [other.text]


def test_query_skips_empty_scoped_prose_and_keeps_general_evidence(fiscal_query):
    pipeline, _, query = fiscal_query
    table = _filing("statement", TABLE_TEXT, section="item_8_table")
    other = _filing(
        "prior", "Battery distribution remained flat.", period=date(2024, 12, 31)
    )
    pipeline.store_chunks(
        [table, other], {table.chunk_id: _vector(0.8), other.chunk_id: _vector(0.9)}
    )

    with patch.object(
        pipeline.vector_store,
        "search_with_hashes",
        wraps=pipeline.vector_store.search_with_hashes,
    ) as dense_search:
        result = query(top_k=2)

    assert result["trace"]["period_scoped"] == []
    assert result["trace"]["table_lane"] == [table.chunk_id]
    assert {citation["excerpt"] for citation in result["citations"]} == {
        table.text,
        other.text,
    }
    assert all(
        call.kwargs.get("filter_ids") != set() for call in dense_search.call_args_list
    )


@pytest.mark.parametrize("path", ["ranked", "reported-fallback"])
def test_query_rechecks_comparative_table_before_it_can_displace_prose(
    fiscal_query, path
):
    pipeline, retriever, query = fiscal_query
    table = _filing("statement", TABLE_TEXT, date(2026, 12, 31), "item_8_table")
    other = _filing("battery", "Battery distribution remained flat.")
    vectors = {table.chunk_id: _vector(0.7), other.chunk_id: _vector(0.9)}
    pipeline.store_chunks([table, other], vectors)
    if path == "reported-fallback":
        pipeline.vector_store.remove([table.chunk_id])
    before = query(top_k=1)
    assert before["trace"]["table_lane"] == [table.chunk_id]
    assert [citation["excerpt"] for citation in before["citations"]] == [table.text]

    result = _correct_during_scoped_search(
        pipeline,
        retriever,
        replace(table, period_end=date(2024, 12, 31)),
        vectors[table.chunk_id],
        lambda: query(top_k=1),
    )

    assert [citation["excerpt"] for citation in result["citations"]] == [other.text]
    assert result["trace"]["table_lane"] == []
