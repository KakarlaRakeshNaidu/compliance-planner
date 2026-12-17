# Architecture

This page explains the main design choices and why they were made. The [README](../README.md) covers how to run the service and where the code lives.

The service, `evaluate` and `optimize` all run the same pipeline class, so what gets measured is exactly what gets served. At startup the service builds one router, one limiter and one ledger, shared by every request.

## Documents

| Choice | Why |
| --- | --- |
| A document's id is its file name. | It matches the brief's example and needs no lookup table. |
| PDF pages are counted from the first page of the file. | Several files have printed page numbers that are missing or restart. |
| Word files are split into pseudo-pages of 20 paragraphs. | Word files have no pages, and anyone can recount paragraphs without Word. |
| A chunk is one clause, at most 50 words, with its lead-in kept beside it. | A citation can then be the whole clause, and it never crosses a page. |
| Struck-through text is dropped while parsing. | One file marks deleted clauses with a line through them, and an answer must not quote a removed rule. |
| Eight lines printed as images in one file are restored from the registry. | One of them reverses the meaning of a clause. Each has an anchor that must match exactly once, or ingest stops. |

`config/documents.yaml` is the registry. It records each file's status (`in_force`, `partly_amended`, `superseded`) and which file amends or replaces which. The documents do not say this in a form code can read, so it was written by hand, and every link carries a page and a quote that ingest checks.

It also lists clauses a later document rewrote, each with a pointer to the new clause, and places where two documents in force contradict each other.

`config/topics.yaml` is the obligation register: 27 topics, each with the clauses that decide it. A rule is written as a pointer, "document number, page, words from that page", and ingest finds the clause that holds those words or stops. A few rules are marked `main`: a plan on that topic may not leave them out.

The index is a single SQLite file. It is built in a temporary file and then renamed into place, so nobody ever reads a half-built index. Ingest only rebuilds when the documents, the two config files, the parsing code or the embedding model change, and it reuses the vector of every clause whose text stayed the same. The Docker image is built with the documents and a finished index inside; the container still runs ingest on every start, in case `config/` was edited.

## Finding the rules

- Register first. The analyze step picks topics, and their clauses take up to 80% of the context. Search alone found about half of the clauses the evaluation set expects, because a scenario seldom uses the words of every rule that applies to it.
- Search fills the rest. Keyword search (BM25) finds exact terms such as "static IP", a small local embedding model finds the same idea in other words, and rank fusion merges the two lists without weights to tune.
- Newest rule only. A clause that was rewritten is shown as its replacement, marked with the old wording, so the answer can say what changed. A superseded document is never shown.
- One copy of a repeated rule. The 2026 circular restates much of the 2025 ones. The draft sees the newest copy, and the citation also names the oldest document in force that says it.
- Words no document uses are listed for the draft. They are where a real open question starts.

## Pipeline

| Step | Runs on | Note |
| --- | --- | --- |
| Analyze | model | Optional, so it gets at most a third of the request's time. If it fails, search picks the topics. |
| Retrieve | code | The budget is 4,000 tokens, which fits free-tier per-minute limits. |
| Draft | model | Asked for JSON in plain words, since many servers reject a JSON mode flag. Rules are cited by clause number, and code turns the number into the quote. |
| Verify | code | The checks described below. |
| Repair | model | Sees only the doubtful points and the clauses that could settle them, so items that passed are never put at risk. |

Three things go to repair: an item that failed a check, an open question the documents seem to answer, and a main rule the draft left out. An item that fails again is dropped and logged. It does not become an open question, because open questions are for what the documents do not say.

Code writes what it can know for certain: the `why` of each step (document, date, what it replaced) and a question for each recorded contradiction an answer rests on.

The scenario is treated as data. It is wrapped in tags, and every prompt says to ignore instructions inside it.

## Citation and support checks

The checks are plain code, because they are the main guard against invented answers and should not depend on a model behaving well.

| Rule | Why |
| --- | --- |
| The quote must appear on the cited page, after fixing case, spacing, curly quotes and line-break hyphens. | Those differences come from copying text, and the words stay the same. |
| The quote must be 6 to 50 words. | Shorter quotes match almost anywhere; longer ones stop showing which sentence the claim rests on. |
| A quote 95% similar to the page is replaced with the page's own words, unless the difference is a number or a negation. | "10" for "100" or "would" for "wouldn't" is a tiny edit that flips the rule. |
| A claim citing only superseded documents is sent to repair. | A real quote from a replaced rule is still the wrong rule. |

A quote can be real and still not say what the sentence above it says, so a second check compares the two. It doubts a sentence that

- states a number its quotes do not have,
- shares less than 40% of its words with its quotes and the scenario,
- puts the exchange's turnaround time on someone else as a deadline, or
- sends someone to the exchange when no quote mentions it.

These are rough signs, so a doubt leads to a rewrite and not straight to removal. They cannot judge meaning; the judge measures what slips through during evaluation.

## Model calls

Every call goes through one router: reserve the cost, wait for the rate limit, call the model, settle the cost, then retry or fall back if needed. The `openai` and `anthropic` adapters turn every provider's replies and errors into the same few types, so the router never looks at a provider's format. Keys are never written to error messages.

### Rate limits

- Limits are sliding windows ("at most N requests in any 60 seconds"), because that is how providers count. A token bucket can let almost twice the limit through in one minute.
- A call holds its estimated input and its whole output cap, and gives back what it did not use when it ends. Waiting requests are ordered by deadline, and each takes the first model of its step that has room. If none will have room in time, the request fails at once with `429` and `Retry-After`. No call starts with less than 5 seconds left.

### Spending

- Before a call, the worst-case cost is reserved against the request cap and the total budget. A call that cannot be covered is never made, so no cap is ever crossed.
- After a call, the real cost is settled: actual usage on success, the full reservation when the provider may have done the work (timeout, 5xx, cut-off reply), and nothing when it refused the call.
- Amounts are kept in whole nano-dollars so totals are exact, and the total is saved to disk.

### Retries and fallback

- Each call gets a share of the time left, so a hanging model cannot use it all: with two models left, a third. The model is then rested for 30 seconds, so other requests do not wait on it too.
- Temporary errors move to the next model at once. Only when every model has failed are they retried, twice at most, with backoff and jitter.
- A daily limit or a cut-off reply also moves to the next model.

The output cap is 4,000 tokens for analyze and 8,000 for draft and repair, because reasoning models spend part of it on thinking. The router asks for less when the model's entry, its per-minute limit or the request's budget has no room for that. If a model refuses the cap or the parameter name, the adapter reads the limit from the error, adjusts and remembers it.

## Evaluation and optimizer

- Every model reply is cached under a hash of the full request, so a run stopped by a daily limit resumes for free. A replay reports its original cost and latency. The live service never caches.
- The judge makes one call per answer, after code has already checked sections, documents and quotes. It only answers what needs reading: which items cover each point, and whether each quote supports its claim. It is the most expensive model unless `--judge` names another.
- A point counts if the answer cites any document in force that states the same rule on the cited page, not only the one the gold set names. The report also shows the stricter number.
- A run that hits a daily limit is marked as stopped and the search goes on with the other models.
- The optimizer estimates each run's cost from the tokens used so far and skips a run that would go over budget.
- Time spent waiting for a free-tier window is left out of latency, because it measures the allowance and not the model.

## Startup

- With no `selected.yaml`, every step uses the first model in `models.yaml`, so the service works before optimize has ever run.
- With no index, the service still starts and answers `503 no_documents` until ingest has run.

## Trade-offs

- Spend and rate limits live in memory, so the service runs one worker. More workers would need a shared store such as Redis.
- Reserving the full output cap can refuse a request that would actually have fit under a tight budget. That is the price of never overspending.
- The optimizer chooses and reports on the same 29 scenarios.
