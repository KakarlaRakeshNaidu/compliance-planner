# Evaluation set

`scenarios.jsonl` holds one scenario per line. Each scenario lists the key points a good answer must cover, where each point belongs in the answer, and which document supports it.

## One line

```json
{"id": "s20", "kind": "amended", "screening": true,
 "scenario": "A research analyst firm whose clients are mutual funds ...",
 "key_points": [
   {"section": "plan",
    "point": "Call recordings with institutional investor clients are not mandatory.",
    "citations": [{"document": "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf", "page": 21,
                   "quote": "the requirement to maintain call recordings of communications with clients which are institutional investors shall not be mandatory"}]}
 ]}
```

| Field | Meaning |
| --- | --- |
| `kind` | What the scenario tests: `brief` (the assignment's three examples, word for word), `not_allowed` (something the rules forbid), `not_settled` (the documents do not answer it), `amended` (a later document changed or replaced an earlier one), `plan` (steps and conditions). |
| `screening` | One or two scenarios of each kind, used by the optimizer for its first cheap pass. They are also part of the full set. |
| `key_points[].section` | Where the point belongs: `plan`, `not_allowed` or `open_questions`. |
| `key_points[].citations` | The supporting document, page and a verbatim quote. Required for `plan` and `not_allowed` points. An open question may cite the passages that conflict. The first citation is the one the point was written from; any after it are other in-force documents that repeat the same quote word for word, found by code, so an answer citing any of them counts. |
| `key_points[].absent` | For an open question only: words that appear in no document. This is what "the documents do not say" rests on. |

The set has 29 scenarios: 3 brief, 10 not allowed, 5 not settled, 5 amended and 6 plan. Prompts were not tuned to the three brief examples.

## How the gold was checked

Plain code checks the labels against the indexed page text (`planner/evaluation/gold.py`):

- Every quote must be on its cited page, word for word after normalization (case, spacing, curly quotes, line-break hyphens). A near match or a quote found on another page counts as a failure.
- No `plan` or `not_allowed` point may cite a superseded document (the 2025 trading software circular and the 2025 edition of the Research Analyst regulations).
- Where another in-force document repeats a gold quote word for word (the 2026 trading software circular restates much of the 2025 standards), that document is added as an accepted citation. The first evaluation run found an answer marked wrong for citing the 2026 restatement.
- Every `absent` term is searched as whole words on all pages of all documents and must not be found. This check caught one wrong claim while the set was written: "machine learning" does appear (16 p89 and 16 p229, about reporting by market infrastructure institutions).

What code cannot check is whether a point is the right reading of the rule. A sample of points was listed for human review; see the write-up for which ones were checked.

## The four measures

- **Accuracy.** For each key point, the judge model names the answer items that cover it. It counts only if one of those items is in the right section and cites one of the expected documents; code checks both. Accuracy is the share of key points covered. This is the number `optimize --min-quality` compares against. Open questions have no expected document, so for them the section is enough.
- **Hallucination rate.** The share of claims (plan steps and not-allowed items) that have no citation, whose quote is not on the cited page (checked by code), or whose quotes the judge says do not support the claim.
- **Cost per answer.** Total notional pipeline cost divided by the number of answers. The judge's cost is not included.
- **Latency.** p50 is the typical answer time. p95 is the time that 95 of 100 answers beat, which shows the slow case. Time spent waiting for a model's per-minute window is left out: on a free tier that measures the allowance, not the model.

One judge call per answer covers all its key points and claims. Run it with `evaluate --eval eval/scenarios.jsonl`; reports go to `reports/evaluate.json` and `reports/evaluate.md`.

## Limits

- The optimizer chooses models on this same set and reports results on it, so its numbers are likely to be somewhat better than on new scenarios.
- A scenario can be answered well with points the gold does not list. Accuracy only measures coverage of the listed points.
