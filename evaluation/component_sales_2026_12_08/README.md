# Which change recovered the pretax figure?

On the same filings, questions, and local models used in the [prior evaluation](../grounded_facts_2026_12_07/README.md), we kept the search changes at `8958ef6` and restored only the generator from `3424444`. This isolated the search wording from the instruction to verify ownership, measure and period.

| Previously graded questions | Earlier prompt and earlier retrieval | Earlier prompt with pretax search expansion | PR at `8958ef6` |
|---|---:|---:|---:|
| Original 16 | 14 | 14 | 16 |
| Income measures, 10 | 8 | 9 | 10 |
| Ownership and dates, 12 | 7 | 7 | 11 |
| Financing and accounting, 10 | 8 | 8 | 7 |

Search expansion alone recovered the cited $245 million pretax figure. In the financing set it reproduced all ten earlier answers verbatim, including the accurate explanation that standalone sales were undisclosed. Restoring the earlier prompt also lost several accurate abstentions on the other sets. We therefore examined the narrower question of whether the public response can identify a cited aggregate that answers a question about a single component.

## Component-sales check

When a direct standalone-sales question receives only a single, cited inclusive sales total naming the requested business, the public route preserves that total and citation and explains that the figure cannot establish the separate contribution. The check recognizes two English question forms. Multi-part requests and answers that specify the component amount have controls in the route tests.

On the ten previously inspected financing questions, the guard changed one answer. It kept the $58 million segment total and explained that the amount does not establish the acquired business’s own contribution. That restored the set to 8/10 from 7/10. Drawn debt and superseded maturity still failed.

On the eight new questions, the prior PR and the candidate both scored 6/8: five correct cited answers and one correct abstention. All eight answers and their citations were identical between those revisions. Both reported combined calibration and maintenance revenue in reply to a calibration-only question. Both quoted the secured term loan's interest rate when asked about unsecured notes. The earlier-prompt comparison scored 5/8 on these questions. These observations support a narrow regression fix; they provide no evidence of improved accuracy on unseen questions.

Across all five sets, 56 candidate requests returned HTTP 200 and each reached the local generator. The prior PR and candidate differed on one answer, with identical returned source IDs and citation records on all 56 cases. The offline repository suite passed 577 tests with zero skips.

[Case-level judgments](verdicts.json) retain the answers and cited source IDs for the comparisons.

## Replay

The cases in this directory were written and labeled independently before the new eight-question replay. The existing financing set had already been inspected and used for development. A correct figure needs a citation supporting its scope, period and unit. An unavailable fact needs an explicit, truthful explanation. All requests enter the denominator.

Run the public route in the [offline replay environment](../public_query_2026_12_07/README.md#replay) using a new output directory:

```sh
python evaluation/public_query_2026_12_07/replay.py \
  --inputs evaluation/component_sales_2026_12_08/inputs.json \
  --completion gemma --encoder /path/to/local/cross-encoder \
  --output /tmp/alpha-component-replay
```

The synthetic filing passages are inserted into disposable SQLite and FAISS stores. The route uses BM25, hashed-token dense embeddings, the cached MiniLM reranker, local Gemma 3 4B and the product's citation handling. This measures neither hosted generation quality nor production corpus coverage.
