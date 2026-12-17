# Optimizer report

Bar: accuracy 0.80. Baseline: analyze=large draft=medium. Judge: large (not searched).

- comparison runs skipped (--no-compare); before is the baseline on the screening scenarios, if it finished there
- 2 runs stopped at a quota: judge on s25: step 'judge': every model failed (large) [provider returned 429: Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_***` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198159, Requested 3465. Please try]. Run the same command again later to finish them from the cache.

Chosen: **analyze=small-fast draft=medium** (repair uses the draft model).

Cost per answer on the full set: before not measured (baseline), after not measured (chosen).

| Stage | Scenarios | Analyze | Draft | Accuracy | Hallucination | Cost/answer | p50 | p95 | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| screen | 6 | large | medium |  |  |  |  |  | stopped: judge on s25: step 'judge': every model failed (large) [provider returned 429: Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_***` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198159, Requested 3465. Please try] |
| screen | 6 | small-fast | medium | 0.91 | 0.00 | $0.00217 | 3.1 s | 5.6 s | ran |
| screen | 6 | medium | medium |  |  |  |  |  | stopped: s01: step 'draft': every model failed (medium) [provider returned 429: Rate limit reached for model `openai/gpt-oss-120b` in organization `org_***` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198563, Requested 4091. Please ] |
| screen | 6 | large | small-fast | 0.77 | 0.07 | $0.00178 | 2.6 s | 6.2 s | ran |
| full | 29 | small-fast | medium | 0.94 | 0.03 | $0.00216 | 3.3 s | 5.6 s | ran |

Accuracy and the other measures are defined in eval/README.md. The search selects on the same scenarios it reports on, so these numbers are likely a little better than on new scenarios.
