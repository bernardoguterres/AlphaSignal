# Income measure and abstention replay

A question about net income previously received a cited operating-income figure. This run compares AlphaSignal `64795c3` with the requested-measure prompt and the public route's check for a directly substituted net-income or operating-income figure. It used synthetic filings, the real HTTP route and cached cross-encoder, hashed-token embeddings, and local Gemma 3 4B. The configured hosted model and production corpus were outside the evaluation.

| Set | Fully correct, baseline | Fully correct, candidate | Correct cited answers, candidate | Fully explained abstentions, candidate |
|---|---:|---:|---:|---:|
| Previously inspected questions | 13/16 | 14/16 | 12/12 | 2/4 |
| Fresh questions | 8/10 | 8/10 | 8/9 | 0/1 |

A separate agent wrote the fresh questions and labels without seeing the application or earlier cases. A separate reviewer froze the grading rules before scoring. The reference to prior-rubric.md in criteria.md means [the original scoring rubric](../public_query_2026_12_07/grading.md). The prompt, model settings, inputs and code for the first candidate replay were fixed before its fresh responses were inspected. A subsequent extension to recognize a common paraphrase produced identical final answers, citations and retrieved IDs on all 26 cases. Model-graded counts from these small sets describe these runs only.

The previously reported net-income substitution now produces a measure-specific abstention. Two other abstentions still incorrectly described the reporting period as missing. The fresh set separated two failure modes:

* **fm06, retrieval.** The filing containing $245 million of income before taxes ranked eighth and fell outside the five returned passages. A separate diagnostic with the same question and a context limit of eight returned the correct figure with its citation.
* **fm08, attribution.** The model gave $210 million of group comprehensive income when asked for the share attributable to noncontrolling interests. Showing all eight passages still produced the incorrect attribution. This question has no supported numeric answer in the fixture.

The diagnostic was run after inspecting these failures. Its results do not enter the table. The default context limit remains five.

The frozen inputs and labels are alongside this report. [Case-level judgments](verdicts.json) include the answers, evidence ranks and scoring reasons. To run the fresh questions through the [existing replay harness](../public_query_2026_12_07/README.md), run from the AlphaSignal root in a clean offline environment with the same model snapshots:

```sh
python evaluation/public_query_2026_12_07/replay.py \
  --inputs evaluation/income_measure_2026_12_07/inputs.json \
  --encoder /path/to/local/cross-encoder --completion gemma \
  --output /tmp/alpha-income-replay
```
