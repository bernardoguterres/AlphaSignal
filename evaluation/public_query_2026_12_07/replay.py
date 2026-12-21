"""Blinded route replay. Input contract contains only public passages and requests."""

from collections import Counter
from datetime import date
from hashlib import blake2b
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import argparse
import re
import sys
from urllib.request import Request, urlopen

import yaml
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1]
sys.path.insert(0, str(SOURCE))
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient
from alphasignal.api.dependencies import require_api_key
from alphasignal.api.routes import query
from alphasignal.generation.generator import RAGGenerator
from alphasignal.ingestion import Chunk
from alphasignal.monitoring.metrics import MetricsCollector
from alphasignal.retrieval.reranker import CrossEncoderReranker
from alphasignal.retrieval.retriever import HybridRetriever
from alphasignal.store.metadata_store import MetadataStore
from alphasignal.store.vector_store import VectorStore

DIM = 1536


def embedding(text):
    result = np.zeros(DIM, dtype=np.float32)
    for word in re.findall(r"\w+", text.casefold()):
        bucket = (
            int.from_bytes(blake2b(word.encode(), digest_size=8).digest(), "big") % DIM
        )
        result[bucket] += 1
    return result / (np.linalg.norm(result) or 1)


class LocalEmbedding:
    def embed_texts(self, texts):
        return np.stack([embedding(text) for text in texts])


def quote(messages):
    prompt = messages[-1]["content"]
    passage = prompt.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
    return passage.rstrip(".") + " [Source 1]."


def run(inputs, model_path, output, complete):
    output.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load((SOURCE / "config.yaml").read_text())
    answers = {}
    prompts = {}
    with TemporaryDirectory() as temp, patch("alphasignal.generation.generator.OpenAI"):
        store = MetadataStore(str(Path(temp) / "metadata.db"))
        index = VectorStore(str(Path(temp) / "index"), dim=DIM)
        index.load()
        chunks = [
            Chunk(
                chunk_id=doc["id"],
                ticker=doc["ticker"],
                date=date.fromisoformat(doc["date"]),
                text=doc["text"],
                source=doc.get("source", "Blinded evaluation passage"),
                doc_type=doc.get("doc_type", "10-K"),
                section=doc.get("section", "item_7"),
                url=doc.get("url", "https://example.invalid/" + doc["id"]),
                token_count=len(doc["text"].split()),
                chunk_index=0,
                total_chunks=1,
            )
            for doc in inputs["docs"]
        ]
        store.add_chunks(chunks)
        index.add(
            np.stack([embedding(chunk.text) for chunk in chunks]),
            [chunk.chunk_id for chunk in chunks],
            {chunk.chunk_id: chunk.content_hash for chunk in chunks},
        )
        index.save()
        retriever = HybridRetriever(cfg, LocalEmbedding(), index, store)
        retriever.build_bm25_index()
        reranker = CrossEncoderReranker(
            str(model_path),
            window_words=cfg.get("retrieval", {}).get("rerank_window_words", 0),
        )
        generator = RAGGenerator(cfg)

        def create(*, messages, **kwargs):
            prompts[current] = messages
            message = SimpleNamespace(content=complete(messages))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)], usage=None
            )

        generator.client.chat.completions.create.side_effect = create
        state = SimpleNamespace(
            config=cfg,
            retriever=retriever,
            reranker=reranker,
            generator=generator,
            metrics_collector=MetricsCollector(),
        )
        app = FastAPI()
        app.state.app_state = state
        app.include_router(
            query.router, prefix="/query", dependencies=[Depends(require_api_key)]
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            for case in inputs["cases"]:
                current = case["id"]
                prompts[current] = None
                request = {
                    "query": case["question"],
                    "include_trace": True,
                    **case.get("filters", {}),
                }
                reply = client.post("/query/", json=request)
                try:
                    response = reply.json()
                except ValueError:
                    response = reply.text
                answers[current] = {"status": reply.status_code, "response": response}
                for name, data in [("responses", answers), ("prompts", prompts)]:
                    destination = output / (name + ".json")
                    staging = destination.with_suffix(".partial")
                    staging.write_text(json.dumps(data, indent=2) + "\n")
                    staging.replace(destination)
    print(
        "docs",
        len(chunks),
        "cases",
        len(answers),
        "statuses",
        dict(Counter(r["status"] for r in answers.values())),
        "completion calls",
        sum(v is not None for v in prompts.values()),
    )


def local_completion(messages):
    body = {
        "model": "gemma3:4b",
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 256},
    }
    request = Request(
        "http://127.0.0.1:18444/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        payload = json.load(response)
    return payload["message"]["content"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder",
        required=True,
        type=Path,
        help="Local cross-encoder snapshot directory",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for raw responses and prompts",
    )
    parser.add_argument("--completion", required=True, choices=("quote", "gemma"))
    parser.add_argument(
        "--inputs",
        type=Path,
        default=ROOT / "inputs.json",
        help="JSON fixture containing only the synthetic filings and questions",
    )
    args = parser.parse_args()
    if not args.encoder.is_dir():
        parser.error("--encoder must be an existing local model directory")
    run(
        json.loads(args.inputs.read_text()),
        args.encoder.resolve(),
        args.output,
        quote if args.completion == "quote" else local_completion,
    )
