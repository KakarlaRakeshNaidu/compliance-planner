# Architecture

This page explains the main design choices and why they were made. The [README](../README.md) covers how to run the service and where the code lives.

The service, `evaluate` and `optimize` all run the same pipeline class, so what gets measured is exactly what gets served. At startup the service builds one router, one limiter and one ledger, shared by every request.

## Documents

| Choice | Why |
| --- | --- |
| A document's id is its file name. | It matches the brief's example and needs no lookup table. |
| PDF pages are counted from the first page of the file. | Several files have printed page numbers that are missing or restart. |
| Word files are split into pseudo-pages of 20 paragraphs. | Word files have no pages, and anyone can recount paragraphs without Word. |
| Chunks never cross a page. | Every passage maps to one page that can be cited. |
| Struck-through text is dropped while parsing. | One file marks deleted clauses with a line through them, and an answer must not quote a removed rule. |
| Eight lines printed as images in one file are restored from the registry. | One of them reverses the meaning of a clause. Each has an anchor that must match exactly once, or ingest stops. |

`config/documents.yaml` is the registry. It records each file's status (`in_force`, `partly_amended`, `superseded`) and which file amends or replaces which. The documents do not say this in a form code can read, so it was written by hand, and every link carries a page and a quote that ingest checks.

The index is a single SQLite file. It is built in a temporary file and then renamed into place, so nobody ever reads a half-built index. Ingest only rebuilds when the documents, the registry, the parsing code or the embedding model change, which is why the container can run it on every start.

## Search

- Keyword search (BM25) finds exact terms such as "static IP". A small local embedding model finds the same idea in different words. Rank fusion merges the two lists without having to tune weights between two different scores.
- The 2026 trading software circular repeats most of the 2025 one. When an old passage is almost all repeated in the newer document, the old one is dropped, unless the question is about what changed.
- Each passage is labelled with its document, page, date and status, so the model knows when it is reading superseded text.

## Pipeline

| Step | Runs on | Note |
| --- | --- | --- |
| Analyze | model | Optional. If it fails, search runs on the raw scenario. |
| Retrieve | code | Passages are cut to fit free-tier per-minute token limits. |
| Draft | model | Asked for JSON in plain words, since many servers reject a JSON mode flag. The reply is checked against the same types the API returns. |
| Verify | code | The citation check described below. |
| Repair | model | Sees only the failed items, so items that passed are never put at risk. |

Two details matter more than they look:

- A repair call is never allowed to be bigger than the draft call. A repair carries the failed items on top of the passages, and without this rule it outgrew the 8,000-token per-minute window on every Groq model and never ran. The lowest-ranked passages are dropped first.
- The scenario is treated as data. It is wrapped in tags, and every prompt says to ignore instructions inside it.

## Citation check

The check is plain code, because it is the main guard against invented answers and should not depend on a model behaving well.

| Rule | Why |
| --- | --- |
| The quote must appear on the cited page, after fixing case, spacing, curly quotes and line-break hyphens. | Those differences come from copying text, and the words stay the same. |
| The quote must be 6 to 40 words. | Shorter quotes match almost anywhere; longer ones stop showing which sentence the claim rests on. |
| A quote 95% similar to the page is replaced with the page's own words, unless the difference is a number or a negation. | "10" for "100" or "would" for "wouldn't" is a tiny edit that flips the rule. |
| A claim citing only superseded documents is sent to repair. | A real quote from a replaced rule is still the wrong rule. |

The check cannot tell whether a quote supports the claim. The judge measures that during evaluation.

## Model calls

Every call goes through one router: reserve the cost, wait for the rate limit, call the model, settle the cost, then retry or fall back if needed. The `openai` and `anthropic` adapters turn every provider's replies and errors into the same few types, so the router never looks at a provider's format. Keys are never written to error messages.

### Rate limits

- Limits are sliding windows ("at most N requests in any 60 seconds"), because that is how providers count. A token bucket can let almost twice the limit through in one minute.
- Each call books its start time on arrival, so requests keep their order. If the booked start is past the deadline, the request fails at once with `429` and `Retry-After` instead of waiting to fail. No call starts with less than 5 seconds left.

### Spending

- Before a call, the worst-case cost is reserved against the request cap and the total budget. A call that cannot be covered is never made, so no cap is ever crossed.
- After a call, the real cost is settled: actual usage on success, the full reservation when the provider may have done the work (timeout, 5xx, cut-off reply), and nothing when it refused the call.
- Amounts are kept in whole nano-dollars so totals are exact, and the total is saved to disk.

### Retries and fallback

- Temporary errors are retried twice on the same model with backoff and jitter.
- A daily limit, a long wait or a cut-off reply moves to the next model in the config.
- In the live service, a model that can start now goes ahead of one whose minute is full. Evaluation and optimize turn this off, so each score belongs to the model being measured.

Output caps are 400 tokens for analyze and 2,500 for draft and repair. Reasoning models spend part of the cap on thinking, and repairing a mostly failed draft means writing nearly a full answer.

## Evaluation and optimizer

- Every model reply is cached under a hash of the full request, so a run stopped by a daily limit resumes for free. A replay reports its original cost and latency. The live service never caches.
- The judge makes one call per answer, after code has already checked sections, documents and quotes. It only answers what needs reading: which items cover each point, and whether each quote supports its claim. It is the most expensive model unless `--judge` names another.
- The optimizer estimates each run's cost from the tokens used so far and skips a run that would go over budget.
- Time spent waiting for a free-tier window is left out of latency, because it measures the allowance and not the model.

## Startup

- With no `selected.yaml`, every step uses the first model in `models.yaml`, so the service works before optimize has ever run.
- With no index, the service still starts and answers `503 no_documents` until ingest has run.

## Trade-offs

- Spend and rate limits live in memory, so the service runs one worker. More workers would need a shared store such as Redis.
- Reserving the full output cap can refuse a request that would actually have fit under a tight budget. That is the price of never overspending.
- The optimizer chooses and reports on the same 29 scenarios.
