"""Public query must distinguish an operating-income figure from net income."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from alphasignal.retrieval import RetrievedChunk

QUESTION = "What net income did Marl Harbor Logistics report for the year ended December 31, 2024?"
SOURCE = "Marl Harbor Logistics recorded consolidated GAAP operating income of $24.8 million for the year ended December 31, 2024."
ANSWER = "Marl Harbor Logistics reported consolidated GAAP operating income of $24.8 million for the year ended December 31, 2024 [Source 1]."


@pytest.mark.parametrize(
    "question,source,answer,abstain",
    [
        (QUESTION, SOURCE, ANSWER, True),
        (
            "What was Acme’s net income?",
            "Operating income was $5 million.",
            "Operating income was $5 million [Source 1].",
            True,
        ),
        (
            "What was Acme's operating income in FY2025?",
            "Acme reported net income of $5 million in FY2025.",
            "Net income was $5 million in FY2025 [Source 1].",
            True,
        ),
        (
            QUESTION.replace("net income", "operating income"),
            SOURCE.replace("consolidated GAAP operating income", "adjusted net income"),
            ANSWER.replace("operating income", "net income"),
            False,
        ),
        (
            "What was Acme’s net income compared with its operating income?",
            "Operating income was $5 million.",
            "Operating income was $5 million [Source 1].",
            False,
        ),
        (
            "What was Acme’s net income?",
            "If losses narrow, operating income was projected at $5 million.",
            "Operating income was $5 million [Source 1].",
            False,
        ),
        (
            "What net income did Acme report as a percentage of sales?",
            "Operating income was $5 million.",
            "Operating income was $5 million [Source 1].",
            False,
        ),
        (QUESTION.replace("net income", "operating income"), SOURCE, ANSWER, False),
        (
            QUESTION,
            SOURCE.replace("operating income", "net earnings"),
            ANSWER.replace("operating income", "net earnings"),
            False,
        ),
        (QUESTION, SOURCE, "Net income is unavailable. " + ANSWER, False),
        (
            "What was operating income and can you calculate net income?",
            SOURCE,
            ANSWER + " Net income cannot be calculated.",
            False,
        ),
        (
            QUESTION,
            SOURCE.replace("operating income", "net income"),
            ANSWER.replace("operating income", "net income"),
            False,
        ),
    ],
)
def test_query_income_measure(client, question, source, answer, abstain):
    state = client.app.state.app_state
    chunk = RetrievedChunk(
        chunk_id="f104",
        ticker="MHLG",
        text=source,
        doc_type="10-K",
        source="Synthetic filing",
        section="item_7",
        date=date(2025, 3, 7),
        url=None,
        dense_score=1,
        sparse_score=1,
        hybrid_score=1,
    )
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=answer))], usage=None
    )
    with patch.object(state.retriever, "retrieve", return_value=[chunk]), patch.object(
        state.reranker, "rerank", return_value=[chunk]
    ), patch.object(
        state.generator.client.chat.completions, "create", return_value=completion
    ):
        response = client.post(
            "/query/", json={"query": question, "ticker_filter": "MHLG"}
        )

    assert response.status_code == 200
    result = response.json()
    assert result["retrieved_chunk_ids"] == ["f104"]
    assert [item["chunk_id"] for item in result["citations"]] == ["f104"]
    if abstain:
        assert "cannot verify" in result["answer"].lower()
        assert "net income" in result["answer"].lower()
        assert "operating income" in result["answer"].lower()
        assert result["citation_support"] == []
    else:
        assert result["answer"] == answer
