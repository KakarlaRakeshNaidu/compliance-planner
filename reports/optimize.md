# Optimizer report

Bar: accuracy 0.80. Baseline: analyze=large draft=medium. Judge: large (not searched).

- the baseline (analyze=large draft=medium) misses the bar on the screen: accuracy 0.38 < 0.80
- no model came within 0.05 of the bar on the screen
- nothing met --min-quality 0.80; best found: analyze=small-fast draft=medium with accuracy 0.51 on 29 scenarios

Chosen: **analyze=small-fast draft=medium** (repair uses the draft model).

Cost per answer on the full set: before $0.00303 (baseline), after $0.00292 (chosen).

| Stage | Scenarios | Analyze | Draft | Accuracy | Hallucination | Cost/answer | p50 | p95 | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| screen | 6 | large | medium | 0.38 | 0.22 | $0.00346 | 7.0 s | 31.2 s | ran |
| screen | 6 | small-fast | medium | 0.48 | 0.27 | $0.00311 | 6.9 s | 12.3 s | ran |
| screen | 6 | medium | medium | 0.43 | 0.14 | $0.00316 | 7.2 s | 12.4 s | ran |
| screen | 6 | large | small-fast | 0.29 | 0.39 | $0.00184 | 4.6 s | 31.4 s | ran |
| full | 29 | large | medium | 0.51 | 0.17 | $0.00303 | 4.6 s | 28.9 s | ran |
| full | 29 | small-fast | medium | 0.51 | 0.21 | $0.00292 | 6.0 s | 9.5 s | ran: best on the screen |

Accuracy and the other measures are defined in eval/README.md. The search selects on the same scenarios it reports on, so these numbers are likely a little better than on new scenarios.
