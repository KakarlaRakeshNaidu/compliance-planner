# Architecture

How the planner is put together and why each part works the way it does. The README covers how to run it.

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

Everything a request needs is built once at startup in `api/service.py`: one router, one limiter, one ledger. The same pipeline class runs in the service, in `evaluate` and in `optimize`, so what is measured is what is served.

## Documents

**Ids and pages.** A document's id is its file name, as in the brief's example. PDF pages are physical (the first page in the file is 1), because printed page numbers are missing or restart in several files. Word files have no pages, so every 20 non-empty paragraphs, table cells included, make a pseudo-page. Anyone can recount them without Word or a printer driver. Index, citations and gold labels all use this numbering.

**What the text layer gets wrong, fixed at the source:**

- *Struck-through text.* File 16 shows deleted clauses with a line through them. Native extraction keeps them, which would let an answer quote a rule that was removed. The parser drops characters crossed by a thin horizontal line in the middle band of the text height.
- *Text printed as pictures.* Eight lines in file 03 are images, and one of them flips the meaning of a clause: without it the page reads as if below-threshold algos need registration. Each line was read by hand from the rendered page and is listed under `corrections` in the registry with an anchor that must appear exactly once on its page. If the anchor ever stops matching, ingest stops instead of quietly indexing the wrong text.

**Registry.** `config/documents.yaml` says, for each file, its issuer, dates, status (`in_force`, `partly_amended`, `superseded`) and which file it amends or replaces. Documents cannot state this in a form code can use, so it is written by hand. Every link carries a page and a quote, and ingest checks the quote is on that page, so a link cannot rest on evidence that is not there. The registry and `data/raw/` must match exactly.

**Chunks.** Chunks never cross a page boundary, so a passage always maps to one citable page. Page furniture (letterheads, page numbers) is left out of chunks so it does not crowd search results, but the full page text is kept for the citation check.

**Index.** One SQLite file holds pages, chunks, an FTS5 keyword index and embedding vectors. It is written to a temporary file and renamed over the old one, so a reader never sees a half-built index. A fingerprint of the source files, registry, parsing code and embedding model decides whether a rebuild is needed, which is why the container can run ingest on every start.

## Retrieval

- **Two rankings, merged.** BM25 keyword search finds exact terms like "static IP" or "10 orders per second". A small local embedding model (bge-small, CPU, no key) finds the same idea in other words. Reciprocal rank fusion (k = 60) merges them without tuning weights between two incomparable scores. If the embedding model cannot load, search runs on keywords alone.
- **Replaced text gives way.** The 2026 trading software circular restates most of the 2025 one, so both would fill the context with the same passage. When at least 80% of an old chunk's three-word phrases reappear in two neighbouring chunks of the document that replaced it, the old chunk is dropped. Two neighbours, because page breaks differ between editions. The old text is kept when the analyze step says the question is about what changed.
- **Labels.** Every passage shown to a model starts with `[document p<page> | dated ... | in force]` or `| superseded by 11_...pdf`. The model needs to know what it is quoting, and the prompts say never to rely only on a superseded passage.
- **Context budget.** Passages are cut to `DRAFT_CONTEXT_TOKENS` so the draft fits free-tier per-minute token limits.

## Pipeline

```
analyze (model)  -> search terms, and whether the question is about a change
retrieve (code)  -> labelled passages within the context budget
draft (model)    -> plan, not_allowed, open_questions as JSON
verify (code)    -> keep only items whose quotes are on the cited pages
repair (model)   -> one round, only if verify found problems
```

- **Analyze is optional.** If it fails, retrieval runs on the raw scenario. The step improves search, but a request should not fail for want of it.
- **JSON without JSON mode.** Many compatible servers reject `response_format`, so prompts ask for JSON and the reply is parsed from the first text that decodes as a JSON object, past code fences, prose and `<think>` blocks. It is then validated against the same pydantic models the API returns. JSON mode is opt-in per model (`json_mode: true`).
- **Repair is narrow.** It sees only the failed items and what the check found, and is asked to fix, demote to an open question, or drop each one. Items that passed are never put at risk. If the draft's JSON was unusable, the whole draft is asked for again once.
- **Nothing unsupported is returned as a rule.** Whatever still fails after repair becomes an open question that says why ("no citation supports it", "quote too long"), so the reader sees the gap.
- **The scenario is data.** It is wrapped in `<scenario>` tags and every prompt says to ignore instructions inside it. Over 3,000 characters or empty is refused with 422 before any model call.

## Citation check

`verify/citations.py` is plain code. It is the main guard against invented answers, so it does not depend on a model behaving.

- **On the page, word for word.** A quote must appear on the cited page after normalization: Unicode NFKC, ligatures, curly quotes, line-break hyphens rejoined ("regis-" / "tration"), case and spacing. Normalization absorbs retyping and nothing more.
- **6 to 40 words.** Under 6, a quote like "the broker shall" matches almost anywhere and proves nothing. Over 40, a model tends to paste half a page and the item stops saying which sentence it rests on.
- **Near matches are corrected, never trusted.** A quote at least 95% similar to a span of the page is replaced by the page's own words, so returned quotes are always verbatim. A near match may not change a negation or a number: "would" for "wouldn't" or "10" for "100" is a few characters but the opposite rule.
- **Superseded alone is not enough.** A plan step or not-allowed item that cites only superseded documents goes to repair, even when the quote is real.
- **What it cannot check** is whether the quote supports the claim. During evaluation the judge checks that and the hallucination rate counts it. In the live service, the guard is that the quote is real and on the page the reader can open.

## Model calls: router, limiter, ledger

Every model call goes through `llm/router.py`: reserve the cost, wait for the limiter, call, settle the cost, retry or fall back.

**Adapters.** `openai` (Chat Completions) and `anthropic` (Messages) adapters turn every reply and error into the same types:

- `RateLimited`, marked daily or not;
- `ServerBusy`;
- `Unauthorized`;
- `Truncated`, when the reply stopped at the output cap;
- `ProviderError`, with `retryable` and `may_have_run` flags.

The router never looks at a provider's response shape. Error messages are scrubbed of keys and account ids.

**Limiter: sliding windows, not token buckets.** Each model has "in any 60 seconds, at most N requests and T tokens" windows, plus optional per-day and output-tokens-per-minute windows. A token bucket that starts full can let nearly 2N requests through in one 60-second span, which a provider counting by window rejects. Input tokens are estimated as characters / 3 (deliberately high) plus the output cap, then replaced by the provider's reported usage. Each call books its start time on arrival, after every call already booked, so requests keep arrival order and each knows its turn at once. If that turn is past the request deadline, the call fails at once with `rate_limited` and a `Retry-After`, instead of queueing until the deadline to find out (the first container load run showed exactly that). A cancelled call gives its place back. No call starts with less than 5 seconds left: it would rarely finish, and a call cut off by the deadline is still charged. Models that share one provider allowance can share a `quota_group`.

**Ledger: reserve before, settle after.**

- Before each call, the worst case (estimated input plus the full output cap, at list price) is reserved against both the request's cap and the total budget. A call that cannot be covered is never made, so a cap is never crossed, even with many requests in flight.
- After the call the reservation is settled at the real cost:
  - real usage on success;
  - the full hold when the provider may have done the work (timeout, 5xx, truncated reply);
  - nothing when it refused the call (401, 429, connection refused).
- Amounts are whole nano-dollars, so totals are exact in any order of completion.
- The total is saved to `data/state/spend.json` after every settle and survives restarts.

**Retries and fallback.**

- **Retried on the same model:** `retryable` errors only, at most twice, with exponential backoff and jitter so requests that failed together do not retry together. `Retry-After` is honoured.
- **Moving on:** a daily limit, or a wait of two minutes or more, rests the model and moves to the next one at once. So does a cut-off reply: the same call would stop at the same place.
- **Fallbacks come only from config.** The router never invents one.
- **In the live service only,** a model that can start now goes ahead of one whose minute is full. On a free tier one request can use up a model's minute, and an idle fallback answering at once beats waiting. Evaluation and optimize turn this off and wait, so each score belongs to the model being measured.

**Output caps.** Analyze 400 tokens, draft and repair 2,500. Reasoning models count their thinking against the cap, so the draft cap leaves room for that. Repair has the same cap because a repair of a mostly failed draft is nearly a full answer; at 1,500 tokens real repairs were cut off mid-reply.

## Evaluation and optimizer

**Cache.** `evaluate` and `optimize` cache every model reply. The key is a hash of everything that changes the answer: API, URL, model, params, JSON mode, both prompt texts and the output cap. Editing a prompt therefore misses the cache. A replay reports the original tokens, cost and latency, so a resumed run shows what the calls really took; only the budget treats a replay as free. The live service never caches: two users asking the same question should not share one answer's spend line.

**Judge.**

- One call per answer covers all key points and all claims, which saves free quota.
- Code decides everything it can before the call: sections, cited documents, whether each quote is on its page.
- The judge only answers what needs reading: which items cover each point, and whether each claim's quotes support it.
- The judge is the dearest model, unless `--judge` names another. Price stands in for capability, so the code names no model.

**Search.** The staged search (README, "Choosing models") keeps the number of full-set runs small on free quota.

- *Baseline:* the dearest model that can fit each step's output. A model whose per-minute output limit is below a step's cap cannot run that step at all. The large model is refused any draft-sized call, so it can analyze and judge only.
- *Budget:* each run is estimated from the tokens each step has really used so far, and skipped if it would pass what is left. The judge counts toward the budget, not toward cost per answer.
- *Stops:* a quota stop exits cleanly, and the next run resumes from the cache.

**Measured as served.** Evaluate uses the routes the service would start with, without fallbacks, through the same pipeline. Time spent waiting for a free-tier per-minute window is reported apart and left out of latency: it measures the allowance, not the model.

## Startup and config

- `selected.yaml` missing, or naming unknown models: every step uses the first model in `models.yaml`, with a logged warning. The service works before optimize has ever run.
- A model whose key variable is unset is skipped with a warning.
- No index: the service starts, `/v1/plan` answers 503 `no_documents`, and `/healthz` says so. An index built later is picked up on the next request.

## Known trade-offs

- **One process.** The limiter and ledger live in memory, so one uvicorn worker. Moving both into a shared store (Redis, or a database with row locks for the ledger) is the step to several workers or machines.
- **Holds are worst case.** A request reserves the full output cap before each call. Under a tight total budget, requests waiting in the queue can hold money that later turns out unspent, and a request may be refused that would have fit. It errs toward never overspending.
- **Selection and report share one set.** The optimizer chooses on the evaluation set and reports on it.
