# Public query replay on synthetic financial filings

At AlphaSignal revision `dca8e6c`, the public query route supplied the labeled filing in all 12 answerable cases. The local Gemma 3 4B model returned the correct fact with its source on all 12. On four questions whose answer was unavailable, it abstained three times. Only one abstention gave a fully accurate explanation. Counting the explanation as part of the answer, 13 of 16 responses were fully correct. Quoting the first ranked passage answered 10 of 16 fully correctly.

## Protocol and evidence

One agent wrote 11 single-fact synthetic filings, 16 questions and the answer key before seeing retrieval or model outputs. Another ran all cases without access to the labels. A separate agent graded the responses against the frozen rubric. These are model-graded, constructed cases. Each of the four unavailable facts had eligible distractor documents. The corpus is intentionally small, and the results were inspected after this run; this set can now be reused for regression.

Both runs exercised the FastAPI query route, a temporary SQLite store, FAISS, BM25, the cached MS MARCO MiniLM cross-encoder, prompt assembly and citation parsing. Dense vectors were normalized hashed word counts. Ingestion and production embedding quality were outside the test. Each completion saw the same ordered evidence in both runs. One completion returned the first passage; the other used Ollama Gemma 3 4B (model digest prefix `a2af6cc3eb7f`, seed 42, temperature 0). The raw response's `model_used` reflects AlphaSignal's configured provider name; the filenames identify the actual completion method. No hosted inference was used.

`inputs.json` and `labels.json` contain the frozen cases and gold evidence. `grading.md` specifies the scoring rules. The two responses files retain the original HTTP statuses, answers, citation mappings and stage traces. Compare case q13 for the difference between an accurately quoted operating income and the net income the user requested.

## Replay

With the AlphaSignal dependencies installed, run from this directory in a clean environment with external networking disabled. The encoder argument points at a local snapshot of `cross-encoder/ms-marco-MiniLM-L-6-v2` (revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`). Use a new output directory each time.

```sh
python replay.py --encoder /path/to/encoder --output /tmp/alpha-quote-run --completion quote
python replay.py --encoder /path/to/encoder --output /tmp/alpha-gemma-run --completion gemma
```

The Gemma option requires an existing loopback-only Ollama service at 127.0.0.1:18444 with `gemma3:4b` already installed. The harness creates disposable stores and sends the route's messages to that service. The portable quote replay reproduced the final prompts, evidence and answers. Some intermediate candidate ordering varied between processes.
