# Does the quoted rate apply to the debt in the question?

In the earlier [component-sales replay](../component_sales_2026_12_08/README.md), the public route answered a question about senior unsecured notes with a 5.40% term-loan rate. At revision `8df4f22`, a fresh replay put the notes issuance first and the term loan second. The first passage gave principal, maturity and use of proceeds. Only the second passage gave a rate. The answer quoted and cited the loan correctly but never explained that this did not establish the requested coupon.

## Outcome

The revised route retains the quoted loan rate and its citation and tells the reader that this figure cannot verify the notes’ rate. The eight-question development set improved from 6/8 to 7/8. The calibration-only revenue question still received a combined figure. All other 48 previously inspected answers stayed identical.

On eight independently authored debt questions the baseline and candidate each scored **6/8**. Both answered all four available facts with a supporting citation and correctly withheld two of the four unavailable rates. Both incorrectly assigned a 4.65% notes coupon to a revolver and a 5.55% equipment-loan rate to an acquisition loan. No fresh verdict changed. One fresh response moved a citation within its explanation of an unobserved benchmark rate. All 64 candidate requests returned HTTP 200 and reached the local model. All retrieved IDs and structured citations matched the reference runs.

The check covers a direct rate question and a single cited statement explicitly naming a different debt instrument. It verifies that the quoted rate statement occurs in the source and skips ambiguous shared-rate statements. The fresh errors are a different failure: the generated answer assigns a figure to the requested instrument even though the source attributes it elsewhere. Further evaluation needs to check which instrument owns the figure **in the cited passage**.

[Per-question answers, citations and judgments](verdicts.json) document the eight development and eight independent questions. Two scratch versions of the check were run. The final version broadened exclusions for shared-rate wording. Its answer text, retrieved IDs and structured citations matched the independently graded version on all 16 of those questions.

## Evaluation

An independent author froze eight synthetic questions and their labels before running them. The generator and implementation received no labels. A separate reviewer used the [existing rubric](../public_query_2026_12_07/grading.md) to judge the first complete baseline and candidate runs. Correct answers require a citation supporting the requested instrument, rate and date. For an unavailable rate, a response must explicitly and accurately explain the evidence gap. All eight questions count in each run.

Run the [offline harness](../public_query_2026_12_07/README.md#replay) using a new output directory:

```sh
python evaluation/public_query_2026_12_07/replay.py \
  --inputs evaluation/instrument_rates_2026_12_08/inputs.json \
  --completion gemma --encoder /path/to/local/cross-encoder \
  --output /tmp/alpha-instrument-replay
```

The harness posts to FastAPI with temporary SQLite and FAISS stores, BM25, hashed-token dense vectors, the cached MiniLM cross-encoder and local Gemma 3 4B. External ingestion, production embeddings, hosted generation and operating data are outside this experiment.
