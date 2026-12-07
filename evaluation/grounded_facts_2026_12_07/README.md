# Accounting measures and cited answers

This experiment asks whether a reader of the public query response gets the requested financial fact, including its owner, accounting basis and reporting date. A correct amount from the wrong line of a filing fails. When the requested fact is unavailable, a response must withhold the figure and give a truthful explanation.

## Results

| Question set | Baseline fully correct | Candidate fully correct |
|---|---:|---:|
| Original regression set | 14/16 | 16/16 |
| Income-measure regression set | 8/10 | 10/10 |
| Ownership, dates and scope | 7/12 | 11/12 |
| Fresh financing and accounting holdout | 8/10 | 7/10 |

The pretax earnings query previously missed the relevant tax note in its top five passages. Expanding the search wording to include “income before income taxes” brought that note to rank one. The answer cited the correct $245 million figure. The generator still received the original question.

On the fresh holdout the candidate cited the correct passage on all six answerable questions. Of the four unavailable facts, it explicitly withheld only the inventory write-down. Both revisions confused $46 million available to borrow with the amount already drawn, and both supplied an amended maturity when asked for its predecessor. On the acquired business’s standalone sales, the baseline explained that the segment total included the business and its separate contribution was undisclosed. The candidate stated the segment total and ended there. The retrieved passages and the question text sent to the model matched the baseline byte for byte on all ten financing questions. This regression blocks a claim that the revised prompt improves unseen answers.

In the scope set both revisions reported a $120 million undrawn facility as outstanding debt. An additional borrowing instruction tested during development left that answer wrong and introduced errors on ownership and adjusted operating income. That instruction was discarded. The fresh financing scores above reflect the candidate frozen before its responses were examined.

[Case-level results](verdicts.json) include the returned source IDs, citations, answers and judgments. The baseline scores on the first two sets come from the [earlier income-measure experiment](../income_measure_2026_12_07/verdicts.json). The model digest was `a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a`.

## Method

The baseline is `3424444`. The first two sets were already inspected during development. The 12-question scope set was written and labeled independently before its first replay. Its filing-capacity question was subsequently used for diagnosis. A second author froze a separate financing set before any of its answers were seen. Candidate selection used the development cases. A separate agent graded the answers against the [original rubric](../public_query_2026_12_07/grading.md) and the frozen answer keys.

Every replay posted the questions to the FastAPI `/query/` route with their original filters. The harness built SQLite, FAISS and BM25 stores from the supplied synthetic passages, reranked them using the local MS MARCO MiniLM cross-encoder and generated answers with local Gemma 3 4B, seed 42, temperature zero. The synthetic dense embedding is a normalized hashed word count. The replay bypasses external document collection, paid embedding and hosted generation. These descriptive counts apply to this setup.

## Reproduction

Use the [public query replay setup](../public_query_2026_12_07/README.md#replay). From the AlphaSignal checkout run the following with a local encoder path and a new output directory. Change the input path to run the other sets. The comparison baseline uses the same input files and model versions with the harness and product source at `3424444`.

```sh
python evaluation/public_query_2026_12_07/replay.py \
  --inputs evaluation/grounded_facts_2026_12_07/financing/inputs.json \
  --encoder /path/to/local/ms-marco-MiniLM-L-6-v2 \
  --completion gemma --output /tmp/alpha-financing-replay
```

The scorer checks the answer text, its numbered citation and the cited passage. For an abstention, it checks the explanation against all eligible passages. Each question contributes one strict verdict. Every returned response stays in the denominator. Repetitions on the same set document development decisions.
