# Evaluation set

`scenarios.jsonl` holds one scenario per line. Each scenario lists the key points a good answer has to cover, the section of the answer each point belongs in, and the document that supports it.

## One scenario

Scenario s20, field by field:

| Field | Value |
| --- | --- |
| `id` | s20 |
| `kind` | amended |
| `screening` | true |
| `scenario` | A research analyst firm whose clients are mutual funds and insurance companies asks whether, from December 2026, it must keep call recordings of its conversations with them. |

Its two key points:

| Section | Point | Citation |
| --- | --- | --- |
| plan | Call recordings with institutional investor clients are not mandatory. | `14_SEBI_RA-Regulations_as-of-2026-10-10.pdf`, page 21: *"the requirement to maintain call recordings of communications with clients which are institutional investors shall not be mandatory"* |
| plan | Other records are kept for at least five years. | `14_SEBI_RA-Regulations_as-of-2026-10-10.pdf`, page 21: *"All records shall be maintained either in physical or electronic form and preserved for a minimum period of five years"* |

What each field means:

| Field | Meaning |
| --- | --- |
| `kind` | What the scenario tests: `brief` (the assignment's three examples, word for word), `not_allowed` (something the rules forbid), `not_settled` (the documents do not answer it), `amended` (a later document changed or replaced an earlier one), `plan` (steps and conditions). |
| `screening` | One or two scenarios of each kind, used by the optimizer for its first cheap pass. They are also part of the full set. |
| `key_points[].section` | Where the point belongs: `plan`, `not_allowed` or `open_questions`. |
| `key_points[].citations` | The supporting document, page and a verbatim quote. Required for `plan` and `not_allowed` points. An open question may cite the passages that conflict. The first citation is the one the point was written from; any after it are other in-force documents that repeat the same quote word for word, found by code, so an answer citing any of them counts. |
| `key_points[].absent` | For an open question only: words that appear in no document. This is what "the documents do not say" rests on. |

There are 29 scenarios: 3 brief, 10 not allowed, 5 not settled, 5 amended and 6 plan.

## How the gold was checked

Code checks the labels against the indexed page text (`planner/evaluation/gold.py`):

- Every quote has to be on its cited page, word for word after normalization (case, spacing, curly quotes, line-break hyphens). A near match, or a quote that turns up on a different page, counts as a failure.
- No `plan` or `not_allowed` point may cite a superseded document, meaning the 2025 trading software circular or the 2025 edition of the Research Analyst regulations.
- When another in-force document repeats a gold quote word for word, that document is added as an accepted citation. The 2026 trading software circular restates much of the 2025 standards, and the first evaluation run marked an answer wrong for citing the 2026 restatement.
- Every `absent` term is searched for as whole words across every page of every document, and must not be found. This check caught one wrong claim while the set was being written: "machine learning" does appear, on 16 p89 and 16 p229, in passages about reporting by market infrastructure institutions.

Code cannot tell whether a point is the right reading of the rule. Ten points where the reading matters most were checked against the cited pages in context, one each from s02, s05, s06, s13, s16, s17, s18, s19, s20 and s24, and all ten held. The registry's statuses and links, and the eight lines restored in file 03, were checked the same way against the rendered pages.

## The four measures

- Accuracy. For each key point, the judge model names the answer items that cover it. The point only counts if one of those items is in the right section and cites a document in force that states the rule, and code checks both. The documents repeat each other, so any of them may be cited: the expected one, or another whose cited text the judge confirms says the same. `accuracy_expected_documents_only` in the report is the stricter number, for the expected documents alone. Accuracy is the share of key points covered, and it is the number `optimize --min-quality` is compared with. Open questions have no expected document, so for them being in the right section is enough.
- Hallucination rate. The share of claims (plan steps and not-allowed items) that have no citation, whose quote is not on the cited page (checked by code), or whose quotes the judge says do not support the claim.
- Cost per answer. The total notional pipeline cost divided by the number of answers. The judge's cost is not included.
- Latency. p50 is the typical answer time, and p95 is the time that 95 of 100 answers beat, which shows how slow the slow cases are. Time spent waiting for a model's per-minute window is left out, because on a free tier it measures the allowance rather than the model.

One judge call per answer covers all of that answer's key points and claims. Run it with `evaluate --eval eval/scenarios.jsonl`; the reports go to `reports/evaluate.json` and `reports/evaluate.md`.

## Limits

- The prompts, the checks and the obligation register were improved while looking at results on this set, including the three examples. Scores on unseen scenarios will be lower.
- The optimizer chooses models on this same set and reports results on it, so its numbers are probably somewhat better than it would get on new scenarios.
- A scenario can be answered well with points the gold does not list, because accuracy only measures coverage of the listed points.
