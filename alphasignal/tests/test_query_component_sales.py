"""Exercise standalone sales and the combined total through the public route."""

from datetime import date
from types import SimpleNamespace

import pytest

from alphasignal.retrieval import RetrievedChunk

QUESTION = "How much net sales did Orion cabinetry alone contribute to Alpine in the June quarter?"
TOTAL = "Net sales of the Interiors segment were $58 million, including sales of the acquired Orion cabinetry business from the May 1 acquisition date"
PASSAGE = (
    "Quarterly report. For the quarter ended June 30, "
    + TOTAL[0].lower()
    + TOTAL[1:]
    + "."
)
REVENUE = "Group revenue was £21.5 million, including revenue from Oak Services"


@pytest.mark.parametrize(
    "question,source,claim,abstain",
    [
        (QUESTION, PASSAGE, TOTAL, True),
        ("What was Oak Services’ standalone revenue in 2024?", REVENUE, REVENUE, True),
        (
            "What were the total net sales of the Interiors segment, including Orion cabinetry?",
            PASSAGE,
            TOTAL,
            False,
        ),
        (
            "How much net sales did the Interiors segment alone contribute to Alpine?",
            PASSAGE,
            TOTAL,
            False,
        ),
        (
            QUESTION,
            PASSAGE + " Orion cabinetry contributed $6 million.",
            "Orion cabinetry contributed $6 million",
            False,
        ),
        (
            QUESTION,
            TOTAL + " of which $6 million was attributable to Orion cabinetry.",
            TOTAL + " of which $6 million was attributable to Orion cabinetry",
            False,
        ),
        (
            QUESTION,
            PASSAGE,
            TOTAL + ". The filing gives no separate amount for Orion cabinetry",
            False,
        ),
        (QUESTION, "Revenue of Orion cabinetry alone was $58 million.", TOTAL, False),
        (
            QUESTION,
            "Group sales were $58 million, including $7 million from Orion cabinetry.",
            "Group sales were $58 million, including $7 million from Orion cabinetry",
            False,
        ),
        (
            "How much net sales did Orion cabinetry alone contribute, or what was the segment total if unavailable?",
            PASSAGE,
            TOTAL,
            False,
        ),
        (
            QUESTION,
            PASSAGE + " Orion cabinetry contributed $6 million.",
            TOTAL + ". Orion cabinetry contributed $6 million",
            False,
        ),
        (
            "How much net sales did Orion cabinetry alone contribute and what was the segment total?",
            PASSAGE,
            TOTAL,
            False,
        ),
    ],
    ids=[
        "inclusive-segment",
        "standalone-revenue",
        "segment-request",
        "contributing-segment",
        "separate-figure",
        "quantified-inclusion",
        "already-qualified",
        "source-mismatch",
        "including-component-amount",
        "total-as-fallback",
        "separate-figure-second-sentence",
        "both-amounts-requested",
    ],
)
def test_query_component_sales(client, monkeypatch, question, source, claim, abstain):
    state = client.app.state.app_state
    chunk = RetrievedChunk(
        chunk_id="quarter",
        ticker="ALP",
        text=source,
        doc_type="10-Q",
        source="Synthetic filing",
        section="item_2",
        date=date(2025, 8, 1),
        url=None,
        dense_score=1,
        sparse_score=1,
        hybrid_score=1,
    )
    monkeypatch.setattr(state.retriever, "retrieve", lambda **kwargs: [chunk])
    monkeypatch.setattr(state.reranker, "rerank", lambda **kwargs: [chunk])
    answer = claim + " [Source 1]."
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=answer))], usage=None
    )
    state.generator.client.chat.completions.create.return_value = completion

    response = client.post("/query/", json={"query": question})
    assert response.status_code == 200
    result = response.json()
    assert [citation["chunk_id"] for citation in result["citations"]] == ["quarter"]
    if abstain:
        assert "cannot verify" in result["answer"].lower()
        assert "combined" in result["answer"].lower()
        assert result["answer"].startswith(answer)
        assert result["citation_support"][0]["verdict"] == "supported_lexically"
    else:
        assert result["answer"] == answer
