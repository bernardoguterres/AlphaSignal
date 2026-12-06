"""Verify evidence selection and attribution through the public query route."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from alphasignal.ingestion import Chunk

FILINGS = {
    "old": ("JET", "2024-03-01", "Turbine shipments reached 12 units."),
    "new": ("JET", "2024-06-01", "Turbine shipments reached 24 units."),
    "cost": ("JET", "2024-06-01", "Maintenance spending increased by 8 percent."),
    "peer": ("AIR", "2024-05-01", "Turbine shipments reached 35 units."),
    "land": ("AIR", "2024-06-02", "Land purchases totaled 14 acres."),
}
SHIPMENTS = "How many turbine shipments?"


def _embedding(text):
    vector = np.zeros(1536, dtype=np.float32)
    vector[:3] = [word in text.lower() for word in ("turbine", "maintenance", "land")]
    return vector


def _quote_first_document(*, messages, **kwargs):
    # Use only the passage actually delivered to the completion model.
    prompt = messages[-1]["content"]
    text = prompt.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
    message = SimpleNamespace(content=text.rstrip(".") + " [Source 1].")
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


@pytest.fixture
def evidence_client(client, monkeypatch):
    state = client.app.state.app_state
    retriever = state.retriever
    chunks = [
        Chunk(
            chunk_id=key,
            ticker=ticker,
            date=date.fromisoformat(day),
            text=text,
            doc_type="10-K",
            section="item_7",
            source="Synthetic filing",
            token_count=len(text.split()),
            url=f"https://example.invalid/{key}",
            chunk_index=0,
            total_chunks=1,
        )
        for key, (ticker, day, text) in FILINGS.items()
    ]
    retriever.metadata_store.add_chunks(chunks)
    retriever.vector_store.add(
        np.stack([_embedding(c.text) for c in chunks]),
        [c.chunk_id for c in chunks],
        {c.chunk_id: c.content_hash for c in chunks},
    )
    retriever.vector_store.save()
    retriever.build_bm25_index()
    embed = Mock(side_effect=lambda texts: [_embedding(t) for t in texts])
    monkeypatch.setattr(retriever.embedder, "embed_texts", embed)
    predict = state.reranker.model.predict
    predict.side_effect = lambda pairs: [
        np.dot(_embedding(q), _embedding(text)) for q, text in pairs
    ]
    complete = state.generator.client.chat.completions.create
    complete.side_effect = _quote_first_document
    return client, embed, predict, complete


@pytest.mark.parametrize(
    "question,filters,expected",
    [
        (SHIPMENTS, {"ticker_filter": "JET", "date_to": "2024-05-31"}, "old"),
        (SHIPMENTS, {"ticker_filter": "JET", "date_from": "2024-06-01"}, "new"),
        (SHIPMENTS, {"ticker_filter": "air"}, "peer"),
        (
            SHIPMENTS,
            {
                "ticker_filter": "JET",
                "date_from": "2024-06-01",
                "date_to": "2024-06-01",
            },
            "new",
        ),
        ("How much maintenance spending?", {"ticker_filter": "JET"}, "cost"),
        ("How much land was purchased?", {}, "land"),
        (SHIPMENTS, {"ticker_filter": "NIL"}, None),
        (SHIPMENTS, {"date_to": "2024-02-29"}, None),
        (SHIPMENTS, {"date_from": "2024-09-01"}, None),
        (SHIPMENTS, {"ticker_filter": "AIR", "date_to": "2024-03-01"}, None),
    ],
    ids=[
        "as-of",
        "since",
        "lowercase-ticker",
        "same-day",
        "distinct-measure",
        "all-tickers",
        "unknown-ticker",
        "before-corpus",
        "after-corpus",
        "empty-intersection",
    ],
)
def test_public_query_evidence(evidence_client, question, filters, expected):
    client, embed, predict, complete = evidence_client
    response = client.post("/query/", json={"query": question, "top_k": 1, **filters})
    assert response.status_code == 200
    result = response.json()
    embed.assert_called_once_with([question])
    if expected is None:
        assert result["retrieved_chunk_ids"] == []
        assert result["citations"] == []
        assert (
            result["answer"]
            == "No relevant information found in the knowledge base for this query."
        )
        predict.assert_not_called()
        complete.assert_not_called()
        return

    ticker, day, text = FILINGS[expected]
    assert result["retrieved_chunk_ids"] == [expected]
    (citation,) = result["citations"]
    assert citation["chunk_id"] == expected
    assert citation["ticker"] == ticker
    assert citation["date"] == day
    assert citation["url"] == f"https://example.invalid/{expected}"
    assert citation["excerpt"] == text
    assert result["answer"] == text.rstrip(".") + " [Source 1]."
    assert [s["verdict"] for s in result["citation_support"]] == ["supported_lexically"]
    predict.assert_called_once()
    complete.assert_called_once()
