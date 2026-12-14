# Compliance Planner

Compliance Planner is a web service for Indian algorithmic trading compliance. You describe a business scenario in plain English, and it returns a plan for doing it within the rules: the steps and conditions required, anything the rules forbid along with the nearest allowed alternative, and the points the documents leave open. It draws only on the 16 SEBI and NSE documents supplied with the assignment.

Every rule in an answer carries a citation: the document, the page and a short quote. Before the answer goes out, plain code checks that each quote really appears on the page it cites. A claim that cannot be backed up this way is never presented as a rule; it is turned into an open question that says what is missing.

> This is an engineering exercise, not legal advice. Answers can be incomplete or wrong, so check the cited pages before relying on any of them.

## Contents

1. [What an answer looks like](#what-an-answer-looks-like)
2. [Quick start](#quick-start)
3. [Architecture](#architecture)
4. [Configuring models and keys](#configuring-models-and-keys)
5. [Documents and ingest](#documents-and-ingest)
6. [API reference](#api-reference)
7. [Concurrency, limits and failures](#concurrency-limits-and-failures)
8. [Choosing models with optimize](#choosing-models-with-optimize)
9. [Evaluation](#evaluation)
10. [Results](#results)
11. [Python client](#python-client)
12. [Running the tests](#running-the-tests)
13. [Settings](#settings)
14. [Project layout](#project-layout)
15. [Known limits](#known-limits)

## What an answer looks like

This is a real response to one of the evaluation scenarios, shortened where marked with `...`:

```
POST /v1/plan
{"scenario": "A research analyst selling an algo strategy wants to advertise 'guaranteed 3% monthly returns' and show its own unverified past returns."}

{"plan": [{"step": "Obtain prior approval from the SEBI-recognised supervisory body before issuing the advertisement.",
           "why": "Prior approval is required for any advertisement material.",
           "citations": [{"document": "15_SEBI_2026-02-06_RA-Master-Circular.pdf", "page": 36,
                          "quote": "Prior approval for the advertisement/material shall be obtained from SEBI recognized supervisory body, if any, before issue."}]},
          ...],
 "not_allowed": [{"what": "Advertising a guaranteed 3% monthly return ...", "alternative": "...", "citations": [...]}],
 "open_questions": [{"question": "Has PaRRVA been operational long enough ...?", "why_unclear": "..."}],
 "usage": {"cost_usd": 0.0021035, "input_tokens": 6838, "output_tokens": 2614, "latency_ms": 62297,
           "models": [{"step": "analyze", "model": "small-fast"}, {"step": "draft", "model": "small-fast"},
                      {"step": "repair", "model": "small-fast"}]}}
```

The three sections follow the assignment:

| Section | What it holds |
| --- | --- |
| `plan` | The steps and conditions needed, each with the rule that requires it and at least one citation. |
| `not_allowed` | Anything in the scenario the rules forbid, with the nearest allowed alternative and a citation. |
| `open_questions` | Points the documents do not settle, with the reason they are unclear. The service says so instead of guessing. |

`usage` reports what the answer cost, the tokens it used, how long it took and which model ran each step. Costs are notional; see [notional pricing](#notional-pricing).

## Quick start

You need Docker with Compose, a Groq API key (the free tier is enough) and the 16 supplied documents.

```bash
git clone <this repo> compliance-planner && cd compliance-planner
cp .env.example .env              # then set GROQ_API_KEY in .env
mkdir -p data/raw                 # copy the 16 supplied PDF and Word files here
docker compose up --build         # builds the index on first start, then serves on port 8000
```

In a second terminal:

```bash
curl -s localhost:8000/healthz

curl -s localhost:8000/v1/plan \
  -H 'content-type: application/json' \
  -d '{"scenario": "A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?"}'
```

The first start parses all 16 documents and builds the search index before the service accepts requests. On a fresh clone, on a machine that had built the image before, `docker compose up --build` took about four minutes to become healthy, most of it building the index. On a new machine the first build also installs the Python dependencies and downloads the embedding model, so expect it to take longer. Later starts reuse the index, which is kept in a Docker volume.

To use your own models instead of the shipped Groq ones, see [configuring models and keys](#configuring-models-and-keys).

### Without Docker

You need Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ingest                  # builds data/index/corpus.sqlite (about two and a half minutes)
.venv/bin/serve                   # http://127.0.0.1:8000
```

## Architecture

The work splits into an offline part, which reads the documents once, and an online part, which answers requests. Both are shown below; [docs/architecture.md](docs/architecture.md) explains each choice in more depth.

### Document preparation (offline)

```mermaid
flowchart LR
    raw["data/raw/<br/>14 PDF + 2 Word files"] --> parse["Parse pages<br/>drop struck-through text,<br/>restore text printed as images"]
    reg["config/documents.yaml<br/>status and what replaced what,<br/>each link with page + quote"] --> check["Check every registry<br/>quote on its page"]
    parse --> chunk["Chunks<br/>never cross a page,<br/>labelled with document,<br/>date and status"]
    check --> chunk
    chunk --> index[("SQLite index<br/>pages, chunks,<br/>FTS5 keyword index,<br/>embedding vectors")]
```

`ingest` reads every file in `data/raw/`, splits it into pages, and checks the registry against the page text. PDF pages are counted physically. Word files have no pages, so every 20 paragraphs make one pseudo-page. The result is a single SQLite file holding the full text of every page, the chunks used for search, a keyword index and the embedding vectors.

Two problems in the documents' text layer are fixed here rather than at answer time. One document marks deleted clauses with a strike-through line, and normal text extraction would keep them, so the parser drops struck-through characters. Another document prints eight lines as pictures, one of which reverses the meaning of a clause. Those lines were read by hand and are restored from the registry, against an anchor that has to match exactly once on its page.

### Answering a request (online)

```mermaid
flowchart TD
    S["Scenario"] --> A["1. Analyze, model step<br/>search terms, and whether the<br/>question is about a change"]
    A --> R["2. Retrieve, code step<br/>BM25 and embeddings merged by rank fusion,<br/>in-force text preferred, every passage labelled"]
    R --> D["3. Draft, model step<br/>plan, not_allowed and open_questions as JSON"]
    D --> V{"4. Verify, code step<br/>is every quote on its cited page"}
    V -->|all pass| OUT["Answer"]
    V -->|some fail| REP["5. Repair, model step, once<br/>only the failed items"]
    REP --> V2{"Verify again"}
    V2 -->|pass| OUT
    V2 -->|still failing| OQ["Turned into open questions<br/>that say why"]
    OQ --> OUT
```

1. Analyze turns the scenario into search terms in the documents' own language, and notes whether the question is about how a rule changed. This step is optional: if it fails, retrieval runs on the raw scenario.
2. Retrieve runs two searches and merges them. BM25 keyword search finds exact terms such as "static IP" or "10 orders per second", and a small local embedding model finds the same ideas worded differently. Reciprocal rank fusion merges the two rankings. When an older document and the one that replaced it say the same thing, only the in-force version is kept, unless the question is about the change. Every passage is labelled with its document, page, date and status, so the model knows what it is quoting.
3. Draft asks a model for the answer as JSON in the three sections, using only the retrieved passages.
4. Verify is plain code, and it is the main guard against invented answers. A quote must be 6 to 40 words long and appear on the cited page word for word, after case, spacing, curly quotes and line-break hyphens are normalized. A quote that is at least 95% similar to the page is replaced with the page's exact words, but only if the difference does not change a negation or a number. A plan step that cites only superseded documents also fails.
5. Repair runs at most once, and only when verify found problems. The model sees just the failed items and what was wrong with each, so items that already passed are never put at risk. Anything that still fails is turned into an open question that says why.

### Every model call

```mermaid
flowchart TD
    STEP["Pipeline step"] --> LED["Ledger<br/>reserve the worst-case cost against<br/>the request cap and the total budget"]
    LED --> LIM["Limiter<br/>book a start time inside the model's<br/>per-minute and per-day windows"]
    LIM --> CALL["Provider adapter<br/>OpenAI Chat Completions or Anthropic Messages"]
    CALL -->|success| SET["Settle the real cost"]
    CALL -->|429, 5xx, timeout or cut-off reply| DEC{"Retry or fall back"}
    DEC -->|temporary error| LIM
    DEC -->|next model from config| LED
    SET --> DONE["Result back to the step"]
```

All model calls go through one router, so the rules on spend, rate limits, retries and fallback are enforced in one place. [Concurrency, limits and failures](#concurrency-limits-and-failures) describes how it behaves under load.

## Configuring models and keys

Every model lives in `config/models.yaml`. Nothing in the code names a model, so adding, removing or swapping one is a change to this file only. The service works with any model served through an OpenAI-compatible Chat Completions API or the Anthropic Messages API.

### Model entry fields

The first seven fields are the ones the assignment defines, and they are all that is required:

| Field | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Your name for the model, used in logs, reports and `selected.yaml`. |
| `api` | yes | `openai` (Chat Completions) or `anthropic` (Messages). |
| `base_url` | yes | The API base URL. For `anthropic` it works with or without `/v1`. |
| `api_key_env` | yes | The environment variable that holds the key. The key itself never goes in this file. |
| `model` | yes | The provider's model name. |
| `price_per_million_tokens` | yes | `{input, output}` in US dollars, used for every cost figure. |
| `limits.requests_per_minute` | yes | Requests allowed in any 60 seconds. |
| `limits.tokens_per_minute` | yes | Input plus output tokens allowed in any 60 seconds. |
| `limits.requests_per_day`, `limits.tokens_per_day` | no | Daily caps, for free tiers that have them. |
| `limits.output_tokens_per_minute` | no | For providers that also cap output tokens per minute. A model whose cap is below a step's output size is never used for that step. |
| `provider` | no | Who serves the model, used to prefer a different provider when falling back. Defaults to the host of `base_url`. |
| `quota_group` | no | Give models the same group when the provider counts one shared allowance for them. |
| `json_mode` | no | `true` to send `response_format` for JSON. Off by default, because many compatible servers reject it; replies are parsed as JSON either way. |
| `params` | no | Extra request fields sent as they are, for example `{reasoning_effort: low}`. They can never override the call's own fields. |
| `free_tier` | no | Informational only. |

Unknown fields are ignored, so a configuration written for another system still loads.

### Using your own models

1. Add an entry per model to `config/models.yaml`. An OpenAI-compatible model and an Anthropic model look like this:

   ```yaml
   models:
     - id: my-fast
       api: openai
       base_url: https://api.example.com/v1
       api_key_env: MY_FAST_KEY
       model: vendor-fast-model
       price_per_million_tokens: {input: 0.15, output: 0.60}
       limits: {requests_per_minute: 60, tokens_per_minute: 100000}

     - id: my-strong
       api: anthropic
       base_url: https://api.anthropic.example
       api_key_env: MY_STRONG_KEY
       model: vendor-strong-model
       price_per_million_tokens: {input: 3.00, output: 15.00}
       limits: {requests_per_minute: 50, tokens_per_minute: 40000}
   ```

2. Put each key in `.env` under the name given in `api_key_env`, for example `MY_FAST_KEY=...`. If a key variable is unset, that model is skipped with a warning.
3. Choose which model runs each step. Either run `optimize` (see [choosing models](#choosing-models-with-optimize)), which writes `config/selected.yaml`, or delete `config/selected.yaml`. Without it, or when it names models that no longer exist, every step uses the first model in `models.yaml` and a warning is logged, so the service still starts.
4. Restart the service. In Docker, `config/` is mounted into the container, so `docker compose restart` picks up the change without a rebuild.

### The shipped models

The committed `models.yaml` uses three Groq models on the free tier, all with one key in `GROQ_API_KEY`:

| id | model | input / output price per 1M tokens | limits per model |
| --- | --- | --- | --- |
| small-fast | openai/gpt-oss-20b | $0.17 / $0.36 | 30 req/min, 8,000 tokens/min, 1,000 req/day, 200,000 tokens/day |
| medium | openai/gpt-oss-120b | $0.33 / $0.71 | same |
| large | qwen/qwen3.8-27b | $0.80 / $4.00 | same, plus 1,000 output tokens/min |

The committed `config/selected.yaml`, chosen by `optimize`, runs analyze on small-fast and draft and repair on medium.

### Notional pricing

Free tiers bill nothing, so each entry holds the provider's paid list price instead (checked on 2026-12-11). The ledger, the per-request cap, the total budget and the optimizer all count spend at these prices, so every `cost_usd` you see is what the same calls would cost on a paid plan.

On a free tier the daily limits are what actually constrain the service. 200,000 tokens a day per model comes to roughly 20 to 40 answers. A full evaluation or optimizer run can hit a daily limit partway through; both stop cleanly and pick up from their cache when you run them again later.

## Documents and ingest

Put the supplied files in `data/raw/` under their original names. The file name is the document id used in citations, as in the assignment's example. `config/documents.yaml` and `data/raw/` have to match exactly: ingest stops if it finds a file the registry does not list, or if a listed file is missing, so a stray file can never end up in answers.

```bash
.venv/bin/ingest                 # build data/index/corpus.sqlite
.venv/bin/ingest --force         # rebuild even if nothing changed
.venv/bin/ingest --no-embeddings # keyword search only
```

The registry, `config/documents.yaml`, records each document's issuer, dates and status (`in_force`, `partly_amended` or `superseded`), and which document amends or replaces which. The documents do not state this in a form code can read, so it was written by hand. Every link in it carries a page and a quote, and ingest checks that the quote is on that page.

Ingest only rebuilds when a source file, the registry, the parsing code or the embedding model has changed, so it is safe to run on every start. The container does exactly that before serving; if ingest fails, the service still starts and answers `503 no_documents` until an index exists.

Page numbers in citations are physical: the first page in a PDF is page 1, whatever number is printed on it, because several documents have printed numbers that are missing or restart. Word files are split into pseudo-pages of 20 non-empty paragraphs each (table cells included), which anyone can recount without Word.

Embeddings come from `BAAI/bge-small-en-v1.5`, which runs locally on the CPU through fastembed with no key and no API call. The Docker image has it built in. If it cannot load, search falls back to keywords only and `/healthz` says so.

## API reference

### `POST /v1/plan`

Request body:

| Field | Type | Meaning |
| --- | --- | --- |
| `scenario` | string, 1 to 3,000 characters | The business scenario in plain English. |
| `max_cost_usd` | number, optional | A cap for this request. It can only lower the service-wide `PER_REQUEST_MAX_USD`, never raise it. |

Send an `X-Request-ID` header to tag the request in the logs. Every response carries one, generated if you did not send it.

A successful response is `200` with `plan`, `not_allowed`, `open_questions` and `usage`, as shown in [what an answer looks like](#what-an-answer-looks-like).

### `GET /healthz`

Reports whether documents are indexed (with page and chunk counts), whether search is hybrid or keyword only, which model runs each step, and the spend so far against the total budget.

### Errors

Every error has the body `{"error": {"type": "...", "message": "..."}}`:

| Status | type | When |
| --- | --- | --- |
| 422 | `validation_error` | Empty or over-long scenario (3,000 characters), bad JSON, unknown fields. |
| 402 | `budget_exceeded` | The next call would cross this request's cap. Nothing past the cap is spent. |
| 429 | `rate_limited` | Every model for a step is at its limit and its next turn would come too close to the deadline. Returned at once, with `Retry-After`. |
| 503 | `total_budget_exhausted` | `TOTAL_BUDGET_USD` is spent. The total survives restarts (`data/state/spend.json`). |
| 503 | `no_documents` | No index yet. Run ingest. |
| 503 | `all_providers_failed` | Every model on the route failed. |
| 504 | `timeout` | The request did not finish within `REQUEST_TIMEOUT_S`. |
| 500 | `internal_error` | Anything else. The message never includes internals. |

Logs are written one JSON object per line, each with the request id. They record counts, costs, model ids and error types, and never a scenario, document text or key.

## Concurrency, limits and failures

The service is built to take many requests at once without breaking any model's rate limits, without going over budget, and without losing track of spend.

Each model has sliding windows of the form "in any 60 seconds, at most N requests and T tokens", plus optional daily and output-token windows, matching how providers count. When a call arrives, the limiter books it the earliest start time that fits every window, after the calls already booked, so requests keep their arrival order. If that start time would come too close to the request's deadline, the request gets `429 rate_limited` straight away with a `Retry-After`, instead of waiting until the deadline only to fail. No call is started with less than 5 seconds left, because it would rarely finish and would still be charged.

Before each call, the ledger reserves the worst-case cost (estimated input plus the full output allowance, at list price) against both the request's cap and the total budget. A call that cannot be covered is never made, so neither cap is ever crossed, however many requests are in flight. After the call, the reservation is settled at the real cost: actual usage on success, the full reservation when the provider may have done the work (a timeout, a 5xx or a cut-off reply), and nothing when the provider refused the call. Amounts are kept in whole nano-dollars, so the totals come out exact in any order, and the running total is saved to `data/state/spend.json` so the budget survives restarts.

When a call fails, the router decides what to do from the kind of error:

| What happened | What the router does |
| --- | --- |
| A temporary error (5xx, timeout, per-minute 429) | Retries the same model, at most twice, with exponential backoff and jitter, honouring `Retry-After`. |
| A daily limit, or a wait of two minutes or more | Rests that model and moves straight to the next one. |
| The reply was cut off at the output limit | Moves to the next model, since the same call would stop in the same place. |
| Every model on the route failed | Returns `429`, `503` or `504` with a clear error. |

Fallback models come only from configuration, never from the code. `config/selected.yaml` lists them per step, models from other providers first, since an outage usually takes out one provider at a time; without that file, the other entries in `models.yaml` are used in the same order. In the live service, a model that can start now is tried before one whose minute is already full. Evaluation and optimize turn that off, so each score belongs to the model being measured.

A load test sends 25 requests at once through the real app with scripted providers. It checks that no model exceeds its limits, that fallback works on injected errors, that the ledger equals the sum of every answer's cost, and that a tight total budget is never crossed.

## Choosing models with optimize

The pipeline has three model steps: analyze, draft and repair. `optimize` tests combinations of the configured models against the evaluation set and picks the cheapest combination that meets a quality bar.

```bash
.venv/bin/optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
# in Docker:
docker compose run --rm planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

Testing every combination on every scenario would use far too much quota, so the search runs in stages:

1. Baseline. For each step, take the most expensive model that can produce that step's output. Run this pair on a screening subset of six scenarios, one or two of each kind.
2. Screen. For each step, swap in every other model while the other step keeps the baseline, and run each swap on the same six scenarios. A model survives if its accuracy lands within 0.05 of the bar.
3. Full set. Run the baseline on all 29 scenarios; this is the "cost before". Then run combinations of the surviving models, cheapest first by measured cost, and stop at the first one that meets `--min-quality`, plus one runner-up if the budget allows.
4. If nothing survives the screen, the best screened combination also runs on the full set. If nothing meets the bar, the report says so and the best full-set result is kept.

Repair always uses the draft model, because it only runs when verify finds a problem and a six-scenario screen cannot measure it on its own.

The search writes three files:

| File | Contents |
| --- | --- |
| `reports/optimize.csv` | Every run tried: stage, number of scenarios, model per step, accuracy, hallucination rate, cost per answer, p50 and p95 latency, and status. |
| `reports/optimize.md` | A readable summary, with cost per answer before and after. |
| `config/selected.yaml` | The chosen model per step, with fallbacks: the cheapest passing models on other providers first, then other models on the same provider. |

Spending is controlled in three ways. `--budget-usd` is a hard stop that includes the judge's calls, enforced by the same ledger class the service uses. Before each run, optimize estimates its cost from the tokens measured so far and skips the run if it would cross what is left. `--max-calls` caps the number of new model calls.

Every model reply is cached under a hash of the full request. When a daily limit stops a run, optimize exits with code 3; run the same command later and finished work replays for free with its original cost and latency, while the budget already spent is remembered (`--reset-budget` forgets it). `selected.yaml` is only written once the search finishes. Exit code 4 means nothing could run within the budget.

The judge is fixed and never part of the search: `--judge <id>`, or else the most expensive model in `models.yaml`. The search works on whatever `models.yaml` lists, so a different set of models needs no code change.

On free tiers this takes a while. From an empty cache the search needs more than a day of quota; the committed run took 52 tries over two days, most of that time spent waiting on daily token limits, and spent $0.37. It rewrites `reports/optimize.*` as it goes, so the committed reports and `config/selected.yaml` are from that run. To see it work without the wait, add `--max-calls 20`: it makes a few calls and stops.

## Evaluation

```bash
.venv/bin/evaluate --eval eval/scenarios.jsonl                 # all 29 scenarios
.venv/bin/evaluate --eval eval/scenarios.jsonl --only s01,s08  # selected scenarios
# in Docker:
docker compose run --rm planner evaluate --eval eval/scenarios.jsonl --only s01
```

Evaluate runs the scenarios through the same pipeline the service uses, on the models the service would use, and scores each answer with one judge call. It writes `reports/evaluate.json` and `reports/evaluate.md`. A run stopped by a daily limit exits 3 and resumes from the cache when run again.

`eval/scenarios.jsonl` holds 29 scenarios: the assignment's 3 examples, 10 where something is not allowed, 5 the documents do not settle, 5 where an older document has been amended or replaced, and 6 that ask for a plan. Each lists the key points a correct answer must contain, the section each belongs in, and the supporting document, page and quote. Code checks every gold quote against the indexed page text. [eval/README.md](eval/README.md) describes the format and how the gold was checked.

The four measures are:

| Measure | How it is measured |
| --- | --- |
| Accuracy | For each expected key point, the judge names the answer items that cover it. The point counts only if one of those items is in the right section and cites an expected document, which code checks. Accuracy is the share of key points covered, and it is what `--min-quality` is compared with. |
| Hallucination rate | The share of plan and not-allowed items that have no citation, whose quote is not on the cited page (checked by code), or whose quotes the judge says do not support the claim. |
| Cost per answer | The total notional cost of the pipeline divided by the number of answers. The judge's cost is left out. |
| Latency | p50 is the typical answer time, and p95 is the time 95 of 100 answers beat. Time spent waiting for a free-tier per-minute window is left out, because it measures the allowance and not the model. |

## Results

The committed model search, on the shipped Groq models with a bar of 0.80 (from `reports/optimize.md`):

| Stage | Scenarios | Analyze | Draft | Accuracy | Hallucination | Cost/answer | p50 | p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| screen | 6 | large | medium | 0.38 | 0.22 | $0.00346 | 7.0 s | 31.2 s |
| screen | 6 | small-fast | medium | 0.48 | 0.27 | $0.00311 | 6.9 s | 12.3 s |
| screen | 6 | medium | medium | 0.43 | 0.14 | $0.00316 | 7.2 s | 12.4 s |
| screen | 6 | large | small-fast | 0.29 | 0.39 | $0.00184 | 4.6 s | 31.4 s |
| full | 29 | large | medium | 0.51 | 0.17 | $0.00303 | 4.6 s | 28.9 s |
| full | 29 | small-fast | medium | 0.51 | 0.21 | $0.00292 | 6.0 s | 9.5 s |

No combination reached 0.80, and `selected.yaml` says so. The two full runs tied on accuracy, so the cheaper one was chosen: small-fast for analyze, medium for draft and repair. Cost per answer went from $0.00303 to $0.00292, about 4% less. The saving comes from moving analyze off qwen ($0.80 / $4.00) onto gpt-oss-20b ($0.17 / $0.36); draft and repair use most of the tokens and stayed on medium. The chosen pair also cut p95 from 28.9 s to 9.5 s, at the cost of a slightly higher hallucination rate (0.21 against 0.17).

The search ran before two fixes to the repair step, described in [docs/architecture.md](docs/architecture.md): repair now has the same output cap as the draft, and its prompt is trimmed to fit the same per-minute window. The final evaluation of the chosen pair with both fixes in place (`reports/evaluate.md`) gave the same accuracy and slightly better everything else:

| Run | Accuracy | Hallucination | Cost/answer | p50 | p95 |
| --- | --- | --- | --- | --- | --- |
| search, chosen pair | 0.51 | 0.21 | $0.00292 | 6.0 s | 9.5 s |
| final evaluation | 0.51 (41 of 81 points) | 0.20 (23 of 115 claims) | $0.00281 | 5.5 s | 8.8 s |

Before verify, 42 of the 137 drafted claims in that run had no citation or no quote on the cited page; verify repaired or removed every one. By kind, it covered 18 of 22 key points on not-allowed scenarios, 7 of 15 on the assignment's examples, 7 of 16 on questions the documents do not settle, 6 of 17 on plans and 3 of 11 on amended documents, which remain the weakest.

## Python client

A small typed client lives in `client/`, so another developer can use the service without reading the server code.

```bash
pip install ./client
```

```python
from compliance_planner_client import BudgetExceeded, PlannerClient, RateLimited

with PlannerClient("http://127.0.0.1:8000") as client:
    try:
        answer = client.plan("A broker wants to ...", max_cost_usd=0.02)
    except BudgetExceeded as error:
        print("over the cap:", error.message)
    except RateLimited as error:
        print("try again in", error.retry_after_s, "seconds")
    else:
        for step in answer.plan:
            print(step.step, step.citations[0].document, step.citations[0].page)
        print(answer.usage.cost_usd)
```

`AsyncPlannerClient` has the same methods, used with `await`. Requests and responses are typed (`PlanRequest`, `PlanResponse`, `PlanStep`, `NotAllowed`, `OpenQuestion`, `Citation`, `Usage`, `ModelUsed`). Errors are typed too, all subclasses of `PlannerError`:

| Exception | Raised for |
| --- | --- |
| `ValidationError` | 422: the request was rejected. |
| `BudgetExceeded` | 402, or a spent total budget. |
| `RateLimited` | 429, with `retry_after_s`. |
| `Timeout` | 504, or no response in time. |
| `ServerError` | Any other server error, with its `type`. |

The client retries only 429, 503, 504 and failed connections, at most twice by default, and honours `Retry-After` up to 60 seconds. It never retries a 402 or 422, a spent total budget, or a request that may already be running, because a retried request that did run would be paid for twice. Every attempt sends the same `X-Request-ID`, so retries are easy to follow in the server logs.

## Running the tests

The repo tests use scripted fake providers and a virtual clock, so they need no key, make no network calls and finish in seconds. They cover the service, pipeline, citation check, router, limiter, ledger, optimizer, evaluation and the 25-request load test.

```bash
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

The client has its own tests, run in a separate environment:

```bash
python3.12 -m venv /tmp/clientvenv
/tmp/clientvenv/bin/pip install "./client[dev]"
/tmp/clientvenv/bin/pytest client/tests
```

## Settings

Everything is set through environment variables, and `.env.example` lists them all.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | | Key for the shipped models. Other entries name their own variable. |
| `PER_REQUEST_MAX_USD` | 0.05 | Most one request may spend. |
| `TOTAL_BUDGET_USD` | 5 | Most the service may spend in total, across restarts. |
| `REQUEST_TIMEOUT_S` | 60 | Deadline for one request. |
| `CALL_TIMEOUT_S` | 30 | Deadline for one model call, so a hung call leaves time to fall back. |
| `DRAFT_CONTEXT_TOKENS` | 3500 | How much passage text the draft step sees. |
| `LOG_LEVEL` | INFO | |
| `HOST`, `PORT` | 127.0.0.1, 8000 | The container listens on 0.0.0.0. |
| `MODELS_PATH`, `SELECTED_PATH`, `PROMPTS_PATH` | config/..., prompts | |
| `RAW_PATH`, `DOCUMENTS_PATH`, `INDEX_PATH` | data/raw, config/documents.yaml, data/index/corpus.sqlite | |
| `STATE_PATH` | data/state/spend.json | Where the total spend is kept. |
| `CACHE_PATH` | .cache/calls.sqlite | Model replies cached by evaluate and optimize; the service never caches. |
| `EMBED_MODEL`, `EMBED_CACHE_PATH` | BAAI/bge-small-en-v1.5, .cache/embed | |

## Project layout

```
config/        models.yaml, documents.yaml (registry), selected.yaml (written by optimize)
prompts/       analyze.md, draft.md, repair.md, judge.md
src/planner/
  docs/        PDF and Word parsing, registry, chunks, index, retrieval, the ingest command
  core/        settings, model config, prompts and replies, the pipeline
  verify/      the citation check
  llm/         provider adapters, router, limiter, ledger, cache
  api/         FastAPI app, request and error shapes, the service object
  evaluation/  gold set, judge, the four measures, the evaluate command
  optimize/    staged search, budget guard, reports, the optimize command
eval/          scenarios.jsonl and how it is measured
reports/       optimize.csv, optimize.md, evaluate.json, evaluate.md
client/        the Python client package and its tests
tests/         repo tests, with fake providers
docs/          architecture.md
scripts/       container start, pre-commit secret and commit-message checks
data/          raw documents, index and spend state (not in git)
```

## Known limits

- The service runs a single uvicorn worker, because spend and rate windows live in the process. Several workers would each keep their own budget and limits. Moving them to a shared store such as Redis is the next step.
- Free-tier daily limits cap how many answers are possible in a day, and a full evaluation or search can need more than a day of quota. Both resume from the cache.
- The optimizer chooses models on the evaluation set and reports results on the same set, so its numbers are probably somewhat better than it would get on new scenarios.
- Accuracy only counts the points the gold lists. An answer can be good and make points the gold does not have.
- Verify checks that a quote is on the page. Whether the quote supports the claim is checked by the judge during evaluation; in the live service, the safeguards are that the quote is real and the prompts.
- There is no OCR. Eight lines in one document are printed as pictures and missing from its text layer; they were read by hand from the rendered pages and are restored at ingest from the registry. Word pseudo-pages are a fixed paragraph count and do not match printed pages.
- The corpus is fixed. A new circular has to be added to `data/raw/` and the registry, and then ingest run again.
