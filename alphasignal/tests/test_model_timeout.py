"""A model connection that never answers must not block for long.

The OpenAI library waits 10 minutes per attempt and tries three times. Ingestion
embeds under a lock and has three attempts of its own, so one stuck connection
kept every other ingestion waiting for up to 90 minutes.
"""

import importlib

import pytest


@pytest.mark.parametrize(
    "module, name",
    [
        ("alphasignal.embeddings.embedder", "Embedder"),
        ("alphasignal.generation.sentiment", "SentimentExtractor"),
        ("alphasignal.generation.generator", "RAGGenerator"),
    ],
)
def test_model_calls_give_up_after_a_minute(module, name, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    config = {"sentiment": {"cache_path": str(tmp_path / "cache.json")}}
    needs_cache = [None] if name == "Embedder" else []
    model = getattr(importlib.import_module(module), name)(config, *needs_cache)
    assert (model.client.timeout.read, model.client.timeout.connect) == (60, 5)
