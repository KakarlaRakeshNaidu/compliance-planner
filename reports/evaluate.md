# Evaluation report

Set: `eval/scenarios.jsonl`, 29 answers. Models: analyze small-fast, draft medium, repair medium. Judge: large.

| Measure | Value |
| --- | --- |
| Accuracy | 0.94 (77 of 82 key points) |
| Hallucination rate | 0.03 (7 of 256 claims) |
| Cost per answer | $0.00216 |
| Latency p50 / p95 | 3.3 s / 5.7 s |

Judge spend, not in cost per answer: $0.10907. Latency leaves out time spent waiting for a model's per-minute window. Failed answers: 0. Answers the judge could not score: 0.

| Scenario | Kind | Key points covered | Claims flagged | Cost | Latency | Repaired |
| --- | --- | --- | --- | --- | --- | --- |
| s01 | brief | 7 of 7 | 0 of 15 | $0.00275 | 5.7 s | yes |
| s02 | brief | 5 of 5 | 0 of 16 | $0.00282 | 5.4 s | yes |
| s03 | brief | 4 of 4 | 0 of 8 | $0.00210 | 3.1 s | yes |
| s04 | not_allowed | 3 of 3 | 0 of 11 | $0.00206 | 3.7 s | no |
| s05 | not_allowed | 2 of 2 | 0 of 13 | $0.00249 | 5.2 s | yes |
| s06 | not_allowed | 2 of 2 | 1 of 14 | $0.00268 | 5.5 s | yes |
| s07 | not_allowed | 2 of 2 | 0 of 9 | $0.00183 | 3.6 s | no |
| s08 | not_allowed | 3 of 3 | 0 of 11 | $0.00194 | 4.1 s | no |
| s09 | not_allowed | 2 of 2 | 0 of 10 | $0.00220 | 3.9 s | yes |
| s10 | not_allowed | 2 of 2 | 1 of 7 | $0.00208 | 2.9 s | yes |
| s11 | not_allowed | 2 of 2 | 0 of 10 | $0.00220 | 3.3 s | yes |
| s12 | not_allowed | 2 of 2 | 0 of 9 | $0.00178 | 2.0 s | no |
| s13 | not_settled | 2 of 3 | 0 of 6 | $0.00209 | 3.1 s | yes |
| s14 | not_settled | 3 of 3 | 1 of 11 | $0.00259 | 4.4 s | yes |
| s15 | not_settled | 3 of 3 | 0 of 8 | $0.00226 | 3.5 s | yes |
| s16 | not_settled | 4 of 4 | 0 of 6 | $0.00210 | 2.7 s | yes |
| s17 | not_settled | 3 of 3 | 0 of 10 | $0.00280 | 5.8 s | yes |
| s18 | amended | 2 of 2 | 1 of 3 | $0.00210 | 3.9 s | yes |
| s19 | amended | 1 of 3 | 0 of 6 | $0.00186 | 2.3 s | no |
| s20 | amended | 2 of 2 | 0 of 4 | $0.00159 | 1.6 s | no |
| s21 | amended | 1 of 2 | 0 of 2 | $0.00213 | 2.9 s | yes |
| s22 | amended | 2 of 2 | 0 of 4 | $0.00174 | 2.0 s | no |
| s23 | plan | 3 of 3 | 0 of 11 | $0.00202 | 2.9 s | no |
| s24 | not_allowed | 2 of 2 | 2 of 8 | $0.00179 | 2.9 s | no |
| s25 | plan | 2 of 3 | 0 of 10 | $0.00240 | 4.0 s | yes |
| s26 | plan | 3 of 3 | 0 of 12 | $0.00200 | 3.0 s | no |
| s27 | plan | 3 of 3 | 0 of 7 | $0.00230 | 4.3 s | yes |
| s28 | plan | 3 of 3 | 1 of 10 | $0.00216 | 2.8 s | yes |
| s29 | plan | 2 of 2 | 0 of 5 | $0.00169 | 1.9 s | no |

Missed key points:

- s13 (plan): Below-threshold algos get a generic algo ID from the exchange.
- s19 (plan): It declares cyber incidents for 3 years and gives half-yearly VAPT reports.
- s19 (plan): A proprietor or director needs 2 years of securities market experience.
- s21 (plan): Changes to a registered algorithm need prior exchange registration.
- s25 (plan): Unregistered algo orders carry algo ID 99999.

Before verify, 0 of 242 drafted claims had no citation or no quote found on the cited page; verify repaired or removed them.
