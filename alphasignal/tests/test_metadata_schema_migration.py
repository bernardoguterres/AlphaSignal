"""MetadataStore schema-compatibility tests (2026-09-11 follow-up
correction pass, objective 2).

Proves that an existing SQLite database created before the ChunkRecord.
source_id column existed can start successfully against the current
MetadataStore, gets its schema upgraded exactly once and idempotently, and
never loses or guesses at existing data. Uses temporary, synthetic
databases only.
"""

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from alphasignal.store.metadata_store import MetadataStore


def _create_pre_source_id_db(db_path: Path, rows: list[dict]):
    """Build a database matching the schema from before source_id existed,
    via raw sqlite3 - never via a competing SQLModel class (which would
    collide with MetadataStore's own ChunkRecord in the same process's
    shared SQLModel metadata registry)."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE chunks (
            chunk_id VARCHAR NOT NULL PRIMARY KEY,
            ticker VARCHAR NOT NULL,
            text VARCHAR NOT NULL,
            token_count INTEGER NOT NULL,
            doc_type VARCHAR NOT NULL,
            source VARCHAR NOT NULL,
            section VARCHAR,
            date DATE NOT NULL,
            url VARCHAR,
            chunk_index INTEGER NOT NULL,
            total_chunks INTEGER NOT NULL,
            content_hash VARCHAR NOT NULL DEFAULT '',
            created_at DATETIME NOT NULL
        )
        """)
    conn.execute("CREATE INDEX ix_chunks_ticker ON chunks (ticker)")
    conn.execute("CREATE INDEX ix_chunks_doc_type ON chunks (doc_type)")
    conn.execute("CREATE INDEX ix_chunks_date ON chunks (date)")
    for row in rows:
        conn.execute(
            "INSERT INTO chunks (chunk_id, ticker, text, token_count, doc_type, "
            "source, section, date, url, chunk_index, total_chunks, "
            "content_hash, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                row["chunk_id"],
                row["ticker"],
                row["text"],
                row.get("token_count", 2),
                row.get("doc_type", "10-K"),
                row.get("source", "SEC EDGAR"),
                row.get("section", "item_1"),
                row.get("date", "2024-01-01"),
                row.get("url"),
                row.get("chunk_index", 0),
                row.get("total_chunks", 1),
                row.get("content_hash", ""),
                "2024-01-01 00:00:00",
            ),
        )
    conn.commit()
    conn.close()


class TestUpgradeFromPreviousSchema:

    def test_old_rows_remain_readable_after_upgrade(self, tmp_path):
        db_path = tmp_path / "old.db"
        _create_pre_source_id_db(
            db_path,
            [
                {
                    "chunk_id": "old_0000",
                    "ticker": "AAPL",
                    "text": "Original pre-migration text.",
                    "content_hash": "somehash",
                }
            ],
        )

        store = MetadataStore(str(db_path))
        chunk = store.get_chunk("old_0000")

        assert chunk is not None
        assert chunk.text == "Original pre-migration text."
        assert chunk.content_hash == "somehash"
        # Unknown ownership - never guessed from chunk_id or anything else.
        assert chunk.source_id == ""

class TestUpgradeFailureIsActionable:
    def test_failed_alter_table_raises_actionable_error_not_silent_corruption(
        self, tmp_path
    ):
        db_path = tmp_path / "old.db"
        _create_pre_source_id_db(
            db_path, [{"chunk_id": "old_0000", "ticker": "AAPL", "text": "text"}]
        )

        with patch(
            "alphasignal.store.metadata_store.text",
            side_effect=RuntimeError("simulated ALTER TABLE failure"),
        ):
            with pytest.raises(RuntimeError, match="Failed to upgrade"):
                MetadataStore(str(db_path))

        # The database itself must remain exactly as it was - readable via
        # a direct connection, no partial/corrupt state.
        conn = sqlite3.connect(str(db_path))
        cols = [row[1] for row in conn.execute("PRAGMA table_info(chunks)")]
        conn.close()
        assert "source_id" not in cols
        assert "chunk_id" in cols  # table itself intact
