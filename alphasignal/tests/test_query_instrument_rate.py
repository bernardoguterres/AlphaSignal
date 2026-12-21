"""Exercise a directly requested debt rate against the cited instrument."""

from datetime import date
from types import SimpleNamespace

import pytest

from alphasignal.retrieval import RetrievedChunk

NOTES_QUESTION = "What annual interest rate did Arbor Mills agree to pay on its senior unsecured notes due in 2034?"
LOAN_QUESTION = "What is the interest rate on the secured term loan?"
LOAN = "A term loan that Arbor Mills took out in 2022 carries a fixed annual interest rate of 6.25%"
NOTES = "The senior unsecured notes bear interest at 4.75%"
SHARED = "The term loan and senior unsecured notes both carry a fixed annual interest rate of 6.25%"


@pytest.mark.parametrize(
    "question,claim,source,qualifier",
    [
        (
            NOTES_QUESTION,
            LOAN,
            LOAN + ". The facility is secured by equipment.",
            "senior unsecured notes",
        ),
        (LOAN_QUESTION, NOTES, NOTES, "secured term loan"),
        (
            "What coupon applies to the senior notes?",
            "The term loan has an annual coupon rate of 4.5%",
            "The term loan has an annual coupon rate of 4.5%.",
            "senior notes",
        ),
        (NOTES_QUESTION, NOTES, NOTES, None),
        (LOAN_QUESTION, LOAN, LOAN, None),
        (NOTES_QUESTION, SHARED, SHARED, None),
        (NOTES_QUESTION, LOAN, LOAN + ". The notes carry the same rate.", None),
        (NOTES_QUESTION, LOAN, LOAN + ". Both instruments carry that rate.", None),
        (
            "How does the rate on the notes compare with the term loan rate?",
            SHARED,
            SHARED,
            None,
        ),
        (
            "What is the coupon on the notes and the rate on the term loan?",
            SHARED,
            SHARED,
            None,
        ),
        (
            "What is the coupon on the notes or, if unavailable, the term loan rate?",
            LOAN,
            LOAN,
            None,
        ),
        (
            NOTES_QUESTION,
            "I cannot verify the requested rate from this loan figure. " + LOAN,
            LOAN,
            None,
        ),
        (LOAN_QUESTION, LOAN, LOAN + ". Proceeds will repay the notes.", None),
    ],
    ids=[
        "loan-for-notes",
        "notes-for-loan",
        "coupon-paraphrase",
        "correct-notes",
        "correct-loan",
        "shared-claim",
        "shared-in-source",
        "both-instruments-in-source",
        "compare",
        "both-requested",
        "fallback",
        "already-qualified",
        "refinancing",
    ],
)
def test_instrument_rate(client, monkeypatch, question, claim, source, qualifier):
    state = client.app.state.app_state
    chunks = [
        RetrievedChunk(
            chunk_id=chunk_id,
            ticker="ARB",
            text=text,
            doc_type="10-K",
            source="Synthetic filing",
            section="item_7",
            date=date(2025, 2, 14),
            url=None,
            dense_score=1,
            sparse_score=1,
            hybrid_score=1,
        )
        for chunk_id, text in [
            ("overview", "General business overview."),
            ("debt", source),
        ]
    ]
    monkeypatch.setattr(state.retriever, "retrieve", lambda **kwargs: chunks)
    monkeypatch.setattr(state.reranker, "rerank", lambda **kwargs: chunks)
    state.generator.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=claim + " [Source 2]."))
        ],
        usage=None,
    )

    response = client.post("/query/", json={"query": question})
    assert response.status_code == 200
    result = response.json()
    assert [entry["chunk_id"] for entry in result["citations"]] == ["debt"]
    cited_answer = claim + " [Source 1]."
    if qualifier:
        assert result["answer"].startswith(cited_answer)
        limitation = result["answer"][len(cited_answer) :]
        assert "cannot verify" in limitation
        assert qualifier in limitation
        assert result["citation_support"][0]["sources"] == [1]
        assert result["citation_support"][0]["verdict"] == "supported_lexically"
    else:
        assert result["answer"] == cited_answer
