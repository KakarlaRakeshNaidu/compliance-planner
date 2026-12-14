# Architecture

This page explains how the planner is put together and why each part works the way it does. The README covers how to run it.

## Layout

```
src/planner/
  docs/        parse PDF and Word, registry, chunks, index, retrieval    (offline: ingest)
  core/        settings, model config, prompts and replies, the pipeline
  verify/      citation check (plain code)
  llm/         provider adapters, router, limiter, ledger, cache
  api/         FastAPI app, request and error shapes, the service object
  evaluation/  gold set, judge, the four measures, reports              (evaluate)
  optimize/    staged search, budget guard, reports, selected.yaml      (optimize)
prompts/       analyze.md, draft.md, repair.md, judge.md
config/        models.yaml, documents.yaml, selected.yaml (written by optimize)
client/        separate package: typed sync and async client
```

`api/service.py` builds everything a request needs once, at startup: one router, one limiter and one ledger. The service, `evaluate` and `optimize` all run the same pipeline class, so the thing being measured is the thing being served.

## Documents

A document's id is its file name, as in the brief's example. PDF pages are counted physically (the first page in the file is 1), because several files have printed page numbers that are missing or restart. Word files have no pages, so every 20 non-empty paragraphs, table cells included, make one pseudo-page, which anyone can recount without Word or a printer driver. The index, the citations and the gold labels all use this numbering.

The text layer gets two things wrong, and both are fixed at the source:

- File 16 shows deleted clauses with a line through them. Native extraction keeps that text, which would let an answer quote a rule that has been removed. The parser drops characters crossed by a thin horizontal line in the middle band of the text height.
- Eight lines in file 03 are images. One of them reverses the meaning of a clause: without it, the page reads as if algos below the threshold need registration. Each line was read by hand from the rendered page and listed under `corrections` in the registry, with an anchor that must appear exactly once on its page. If an anchor ever stops matching, ingest stops, so the wrong text never gets indexed without anyone noticing.

`config/documents.yaml` is the registry. For each file it gives the issuer, dates, status (`in_force`, `partly_amended`, `superseded`) and which file it amends or replaces. The documents do not state this in a form code can read, so the registry is written by hand. Every link carries a page and a quote, and ingest checks that the quote is on that page, so a link always has evidence behind it. The registry and `data/raw/` must match exactly.

Chunks never cross a page boundary, so every passage maps to a single page that can be cited. Page furniture such as letterheads and page numbers is left out of chunks so it does not crowd the search results, but the full page text is kept for the citation check.

The index is one SQLite file holding pages, chunks, an FTS5 keyword index and the embedding vectors. It is written to a temporary file and then renamed over the old one, so a reader never sees a half-built index. A fingerprint of the source files, the registry, the parsing code and the embedding model decides whether a rebuild is needed, which is why the container can run ingest on every start.

## Retrieval

- BM25 keyword search finds exact terms such as "static IP" or "10 orders per second". A small local embedding model (bge-small, on the CPU, with no key) finds the same idea phrased differently. Reciprocal rank fusion (k = 60) merges the two rankings, which avoids having to tune weights between two scores on different scales. If the embedding model cannot load, search runs on keywords alone.
- The 2026 trading software circular restates most of the 2025 one, so both would otherwise fill the context with the same passage. When at least 80% of an old chunk's three-word phrases reappear in two neighbouring chunks of the document that replaced it, the old chunk is dropped. It checks two neighbours because page breaks fall in different places in the two editions. The old text stays when the analyze step says the question is about what changed.
- Every passage shown to a model starts with a label: `[document p<page> | dated ... | in force]`, or `| superseded by 11_...pdf`. The model needs to know what it is quoting, and the prompts tell it never to rely only on a superseded passage.
- Passages are cut to `DRAFT_CONTEXT_TOKENS` so the draft call fits inside free-tier per-minute token limits.

## Pipeline

```
analyze (model)  -> search terms, and whether the question is about a change
retrieve (code)  -> labelled passages within the context budget
draft (model)    -> plan, not_allowed, open_questions as JSON
verify (code)    -> keep only items whose quotes are on the cited pages
repair (model)   -> one round, only if verify found problems
```

- Analyze is optional. If it fails, retrieval runs on the raw scenario. The step improves search, and a request should still be answered without it.
- Many compatible servers reject `response_format`, so the prompts ask for JSON in plain words. The reply is parsed from the first piece of text that decodes as a JSON object, skipping code fences, prose and `<think>` blocks, and is then validated against the same pydantic models the API returns. JSON mode can be turned on per model (`json_mode: true`).
- Repair sees only the failed items and what the check found. It is asked to fix each one, turn it into an open question, or drop it, so items that already passed are never put at risk. If the draft's JSON could not be used at all, the whole draft is requested once more.
- A repair call is never allowed to be bigger than the draft call before it. The draft call is sized to fit a model's per-minute token window, but a repair also carries the failed items, and with every passage attached it outgrew the 8,000-token window on every Groq model, so the limiter refused it and the repair never ran. The lowest-ranked passages are dropped first, and passages that a failed item cites are dropped last, since a fix most likely quotes the page it already pointed at.
- Anything that still fails after repair becomes an open question that says why ("no citation supports it", "quote too long"). The reader sees the gap, and no unsupported claim is returned as a rule.
- The scenario is treated as data. It is wrapped in `<scenario>` tags, and every prompt says to ignore instructions inside it. A scenario that is empty or over 3,000 characters is refused with 422 before any model call.

## Citation check

`verify/citations.py` is plain code. It is the main guard against invented answers, so it should not depend on a model behaving well.

- A quote must appear on the cited page after normalization: Unicode NFKC, ligatures, curly quotes, line-break hyphens rejoined ("regis-" / "tration"), case and spacing. Normalization covers retyping and nothing more.
- A quote must be 6 to 40 words long. Below 6, a quote like "the broker shall" matches almost anywhere and proves nothing. Above 40, models tend to paste half a page, and the item stops saying which sentence it rests on.
- A quote at least 95% similar to a span of the page is replaced by the page's own words, so the quotes the service returns are always verbatim. A near match is not allowed to change a negation or a number, though: "would" for "wouldn't" or "10" for "100" is only a few characters, but it is the opposite rule.
- A plan step or not-allowed item that cites only superseded documents goes to repair, even when its quote is real.
- The check cannot tell whether the quote supports the claim. During evaluation the judge checks that, and the hallucination rate counts the failures. In the live service, the safeguard is that the quote is real and sits on a page the reader can open.

## Model calls: router, limiter, ledger

Every model call goes through `llm/router.py`, which reserves the cost, waits for the limiter, makes the call, settles the cost, and then retries or falls back if needed.

The `openai` (Chat Completions) and `anthropic` (Messages) adapters turn every reply and error into the same types:

- `RateLimited`, marked daily or not;
- `ServerBusy`;
- `Unauthorized`;
- `Truncated`, when the reply stopped at the output cap;
- `ProviderError`, with `retryable` and `may_have_run` flags.

The router never looks at a provider's response shape. Keys and account ids are scrubbed from error messages.

### Limiter

Each model has sliding windows of the form "in any 60 seconds, at most N requests and T tokens", plus optional per-day and output-tokens-per-minute windows. A token bucket that starts full can let nearly 2N requests through in one 60-second span, and a provider that counts by window rejects that, so the limiter uses windows instead. Input tokens are estimated as characters / 3, which deliberately errs high, plus the output cap; the estimate is replaced by the provider's reported usage once the call returns.

Each call books its start time on arrival, after every call already booked, so requests keep their arrival order and each one knows its turn immediately. If that turn is past the request deadline, the call fails at once with `rate_limited` and a `Retry-After`. The first load run against the container showed what happens otherwise: requests queued until the deadline only to find out they were too late. A cancelled call gives its place back. No call starts with less than 5 seconds left, because it would rarely finish, and a call cut off by the deadline is still charged. Models that share one provider allowance can share a `quota_group`.

### Ledger

- Before each call, the worst case (estimated input plus the full output cap, at list price) is reserved against both the request's cap and the total budget. A call that cannot be covered is never made, so no cap is ever crossed, even with many requests in flight.
- After the call, the reservation is settled at the real cost:
  - real usage on success;
  - the full hold when the provider may have done the work (timeout, 5xx, truncated reply);
  - nothing when the provider refused the call (401, 429, connection refused).
- Amounts are kept in whole nano-dollars, so totals come out exact whatever order calls finish in.
- The total is saved to `data/state/spend.json` after every settle and survives restarts.

### Retries and fallback

- Only `retryable` errors are retried on the same model, at most twice, with exponential backoff. Jitter keeps requests that failed together from retrying together, and `Retry-After` is honoured.
- A daily limit, or a wait of two minutes or more, rests the model and moves straight to the next one. A cut-off reply does too, since the same call would stop in the same place.
- Fallbacks come only from config; the router never makes one up.
- In the live service only, a model that can start now goes ahead of one whose minute is full. On a free tier a single request can use up a model's minute, and an idle fallback that answers at once is better than waiting. Evaluation and optimize turn this off and wait, so each score belongs to the model being measured.

### Output caps

Analyze gets 400 tokens, and draft and repair get 2,500 each. Reasoning models count their thinking against the cap, and the draft cap leaves room for that. Repair has the same cap as the draft because repairing a mostly failed draft means writing nearly a full answer; at 1,500 tokens, real repairs were being cut off mid-reply.

## Evaluation and optimizer

`evaluate` and `optimize` cache every model reply. The key is a hash of everything that changes the answer: API, URL, model, params, JSON mode, both prompt texts and the output cap. Editing a prompt therefore misses the cache. A replay reports the original tokens, cost and latency, so a resumed run shows what the calls really took; only the budget counts a replay as free. The live service never caches, because two users asking the same question should not share one answer's spend line.

The judge:

- One call per answer covers all the key points and all the claims, which saves free quota.
- Before the call, code settles everything it can: sections, cited documents, and whether each quote is on its page.
- The judge answers only what needs reading: which items cover each point, and whether each claim's quotes support it.
- The judge is the dearest model unless `--judge` names another. Price stands in for capability, so the code does not have to name a model.

The staged search (README, "Choosing models") keeps the number of full-set runs small, which matters on free quota.

- The baseline is the dearest model that can fit each step's output. A model whose per-minute output limit is below a step's cap cannot run that step at all. The large model is refused any draft-sized call, so it can only analyze and judge.
- Each run's cost is estimated from the tokens each step has actually used so far, and the run is skipped if it would go past what is left of the budget. The judge counts toward the budget but not toward cost per answer.
- A quota stop exits cleanly, and the next run resumes from the cache.

Evaluate uses the routes the service would start with, without fallbacks, through the same pipeline. Time spent waiting for a free-tier per-minute window is reported separately and left out of latency, because it measures the allowance and says nothing about the model.

## Startup and config

- If `selected.yaml` is missing or names unknown models, every step uses the first model in `models.yaml` and a warning is logged. The service works before optimize has ever run.
- A model whose key variable is unset is skipped with a warning.
- If there is no index, the service still starts, `/v1/plan` answers 503 `no_documents`, and `/healthz` says so. An index built later is picked up on the next request.

## Known trade-offs

- The limiter and ledger live in memory, so the service runs one uvicorn worker. Moving both into a shared store (Redis, or a database with row locks for the ledger) is the step to several workers or machines.
- A request reserves the full output cap before each call. Under a tight total budget, requests waiting their turn can hold money that later turns out not to be spent, and a request may be refused that would actually have fit. The design accepts that to make sure it never overspends.
- The optimizer chooses models on the evaluation set and reports on the same set.
