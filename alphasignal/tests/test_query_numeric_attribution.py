"""Public response regression using recorded completions on synthetic filing passages."""
from datetime import date
from types import SimpleNamespace

import pytest

from alphasignal.retrieval import RetrievedChunk


@pytest.mark.parametrize("question, passage, completion, abstain", [
    ('How much combined revenue did Nacre Instruments earn from calibration and field repair in fiscal 2025?', 'Nacre Instruments. For fiscal 2025, the combined service revenue for calibration and field repair was $82.6 million. The business completed 1,420 calibration visits during the year.', 'Combined service revenue for calibration and field repair was $82.6 million [Source 1].', False),
    ('How much fiscal 2025 service revenue did Cairn Ferry Systems earn from mooring assistance?', 'Cairn Ferry Systems. Dock inspections generated $14.3 million in service revenue in fiscal 2025. Mooring assistance generated $8.1 million in service revenue that year. Passenger ticket sales were $96 million.', 'Mooring assistance generated $8.1 million in service revenue that year [Source 1].', False),
    ("How much revenue came from Tarn Originals' framing services alone in 2025?", 'Tarn Originals. Restoration and framing brought in a total of $33.7 million during 2025. In a separate activity, the gallery earned $2.8 million in appraisal fees. Framing orders rose 6% during 2025.', 'Restoration and framing brought in a total of $33.7 million during 2025 [Source 1].', True),
    ('How much did Tarn Originals earn in appraisal fees in 2025?', 'Tarn Originals. Restoration and framing brought in a total of $33.7 million during 2025. In a separate activity, the gallery earned $2.8 million in appraisal fees. Framing orders rose 6% during 2025.', 'Gallery earned $2.8 million in appraisal fees in 2025 [Source 1].', False),
    ("What annual interest rate applied to Northway Glassworks' revolving credit facility at December 31, 2025?", 'Northway Glassworks. Under the signed agreements, both the bridge loan and the revolving credit facility bear the same fixed annual interest rate of 6.18% at December 31, 2025. Their maturity dates differ.', '6.18% at December 31, 2025 [Source 1]', False),
    ("What interest rate applied to Hewfern Foods' revolving line of credit at year-end 2025?", 'Hewfern Foods. At year-end 2025 the senior notes carried a 4.36% annual coupon, while the revolving line of credit bore annual interest at 7.82%. Interest expense on the two instruments was $3.2 million in aggregate.', '7.82% [Source 1]', False),
    ('What annual coupon did Hewfern Foods pay on its senior notes at year-end 2025?', 'Hewfern Foods. At year-end 2025 the senior notes carried a 4.36% annual coupon, while the revolving line of credit bore annual interest at 7.82%. Interest expense on the two instruments was $3.2 million in aggregate.', '4.36% annual coupon [Source 1]', False),
    ("What annual interest rate applied to Ockford Optics' revolving credit line at year-end 2025?", 'Ockford Optics. The notes issued in May 2025 carry an annual coupon of 5.74%. The revolving credit line was undrawn at year-end and provided $36 million of available funding. The two instruments mature in 2030.', '5. 74% [Source 1]', True),
    ('What annual interest rate did Sedge Yards pay on its acquisition loan at December 31, 2025?', 'Sedge Yards. On December 31, 2025, the company reported $22 million outstanding on its acquisition loan. It also owed $31 million under its fleet loan, which incurred interest at a fixed annual rate of 7.09%. Both loans are secured.', 'The annual interest rate Sedge Yards paid on its acquisition loan at December 31, 2025, was 7.09%. [Source 1]', True),
    ('What fixed annual interest rate did Sedge Yards pay on the fleet loan at December 31, 2025?', 'Sedge Yards. On December 31, 2025, the company reported $22 million outstanding on its acquisition loan. It also owed $31 million under its fleet loan, which incurred interest at a fixed annual rate of 7.09%. Both loans are secured.', 'The fixed annual interest rate Sedge Yards paid on the fleet loan at December 31, 2025, was 7.09%. [Source 1]', False),
])
def test_scoped_number(client, monkeypatch, question, passage, completion, abstain):
    state = client.app.state.app_state
    chunk = RetrievedChunk(chunk_id="filing", ticker="DEMO", text=passage, doc_type="10-K", source="Synthetic filing", section="item_7", date=date(2026, 2, 20), url=None, dense_score=1, sparse_score=1, hybrid_score=1)
    monkeypatch.setattr(state.retriever, "retrieve", lambda **kwargs: [chunk])
    monkeypatch.setattr(state.reranker, "rerank", lambda **kwargs: [chunk])
    state.generator.client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=completion))],usage=None)
    response = client.post("/query/", json={"query": question})
    assert response.status_code == 200
    result = response.json()
    assert [c["chunk_id"] for c in result["citations"]] == ["filing"]
    if abstain:
        assert "cannot verify" in result["answer"]
        assert not any(c.isdigit() for c in result["answer"].replace("[Source 1]", ""))
        assert result["citation_support"] == []
    else:
        assert result["answer"] == completion
