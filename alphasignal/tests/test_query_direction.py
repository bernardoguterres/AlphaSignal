"""An exact direction reversal must not pass as a cited financial fact."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from alphasignal.retrieval import RetrievedChunk


@pytest.mark.parametrize(
    "texts,answer,abstain",
    [
        (
            ["Maintenance spending increased by 8 percent."],
            "Maintenance spending decreased by 8 percent [Source 1].",
            True,
        ),
        (
            ["FY2023 revenue decreased by 3.5%."],
            "FY2023 revenue increased by 3.5% [Source 1].",
            True,
        ),
        (
            ["Maintenance spending increased by 8 percent."],
            "Maintenance spending increased by 8 percent [Source 1].",
            False,
        ),
        (
            [
                "Maintenance spending increased by 8 percent. Fuel spending decreased by 8 percent."
            ],
            "Fuel spending decreased by 8 percent [Source 1].",
            False,
        ),
        (
            [
                "Maintenance spending increased by 8 percent.",
                "Fuel spending decreased by 8 percent.",
            ],
            "Maintenance spending increased by 8 percent [Source 1]. Fuel spending decreased by 8 percent [Source 2].",
            False,
        ),
        (
            ["It was unclear whether revenue increased by 8 percent."],
            "It was unclear whether revenue decreased by 8 percent [Source 1].",
            False,
        ),
        (
            ["If revenue increased by 8 percent, the target was met."],
            "If revenue decreased by 8 percent, the target was met [Source 1].",
            False,
        ),
        (
            ["Revenue increased by 8 percent. This was a hypothetical scenario."],
            "Revenue decreased by 8 percent. This was a hypothetical scenario [Source 1].",
            False,
        ),
        (
            ["Net income was -8.5 million."],
            "Net income was +8.5 million [Source 1].",
            True,
        ),
        (
            ["Net income was +8.5 million."],
            "Net income was -8.5 million [Source 1].",
            True,
        ),
        (
            ["Net income was -8.5 million."],
            "Net income was -8.5 million [Source 1].",
            False,
        ),
        (
            ["Net income was -0.0 million."],
            "Net income was +0.0 million [Source 1].",
            False,
        ),
    ],
)
def test_direction_in_query_response(client, texts, answer, abstain):
    state = client.app.state.app_state
    chunks = [
        RetrievedChunk(
            chunk_id=f"doc{i}",
            ticker="TEST",
            text=text,
            doc_type="10-K",
            source="synthetic",
            section="item_7",
            date=date(2024, 1, 1),
            url=None,
            dense_score=1,
            sparse_score=1,
            hybrid_score=1,
        )
        for i, text in enumerate(texts)
    ]
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=answer))], usage=None
    )
    with patch.object(state.retriever, "retrieve", return_value=chunks), patch.object(
        state.reranker, "rerank", return_value=chunks
    ), patch.object(
        state.generator.client.chat.completions, "create", return_value=completion
    ):
        response = client.post("/query/", json={"query": "What changed in spending?"})

    assert response.status_code == 200
    result = response.json()
    assert result["retrieved_chunk_ids"] == [chunk.chunk_id for chunk in chunks]
    assert [citation["excerpt"] for citation in result["citations"]] == texts
    if abstain:
        assert "opposite direction" in result["answer"]
        assert answer not in result["answer"]
        assert result["citation_support"] == []
    else:
        assert result["answer"] == answer
