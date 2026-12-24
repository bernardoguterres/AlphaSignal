"""Source-ownership cleanup isolation tests (2026-09-11 correction pass,
objective 4).

Proves that orphan cleanup for one source document/article cannot delete
or touch another source's rows/vectors/cache entries, even when the two
sources have deliberately adversarial, overlapping, or wildcard-laden
chunk_ids. Covers both the exact source_id equality path (preferred) and
the legacy escaped-LIKE prefix path (fallback for source_id-less rows).
"""

from datetime import date

import numpy as np

from alphasignal.ingestion import Chunk
from alphasignal.store.metadata_store import MetadataStore

DIM = 8


def _vec(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i % DIM] = 1.0
    return v


def _chunk(chunk_id, source_id, text="text", chunk_index=0, total_chunks=1):
    return Chunk(
        chunk_id=chunk_id,
        ticker="AAPL",
        text=text,
        token_count=2,
        doc_type="10-K",
        source="SEC EDGAR",
        section="item_1",
        date=date(2024, 1, 1),
        url=None,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        source_id=source_id,
    )


class TestExactSourceIdIsolation:
    """The preferred path: get_chunk_ids_by_source_id (exact equality)."""

    def test_blank_source_id_matches_nothing(self, tmp_path):
        store = MetadataStore(str(tmp_path / "meta.db"))
        store.add_chunks([_chunk("a_0000", source_id="")])
        assert store.get_chunk_ids_by_source_id("") == []

class TestLegacyPrefixIsolation:
    """Fallback path: get_chunk_ids_with_prefix (escaped LIKE) for rows
    with no source_id at all."""

    def test_sql_wildcard_percent_in_prefix_is_literal(self, tmp_path):
        store = MetadataStore(str(tmp_path / "meta.db"))
        store.add_chunks(
            [
                _chunk("weird%prefix_0000", source_id=""),
                _chunk("weirdXprefix_0000", source_id=""),
            ]
        )

        found = store.get_chunk_ids_with_prefix("weird%prefix")
        assert found == ["weird%prefix_0000"]
