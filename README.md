# Compliance Planner

Compliance Planner is a web service that helps a business plan algorithmic trading work in India within the rules. You describe what you want to do in plain English. The service answers with three things: the steps and conditions you need to meet, anything the rules forbid along with the nearest allowed alternative, and the points the rules leave open. It uses only the 16 SEBI and NSE documents supplied with the assignment.

Every rule in an answer cites a document, a page and a short quote. Before the answer goes out, plain code checks that each quote really is on the page it cites. A claim that fails this check is never shown as a rule; it becomes an open question that says what is missing. The answers are an engineering exercise, not legal advice, so check the cited pages before relying on one.

The models behind it are set in one config file, and an `optimize` command measures them on a test set and picks the cheapest combination that is good enough. Rate limits, a spending cap per request, a total budget, retries and fallback to other models keep the service safe under many requests at once.

## Contents

- [An example](#an-example)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Models and keys](#models-and-keys)
- [API](#api)
- [Limits, budget and failures](#limits-budget-and-failures)
- [Choosing models with optimize](#choosing-models-with-optimize)
- [Evaluation and results](#evaluation-and-results)
- [Python client](#python-client)
- [Tests, settings and layout](#tests-settings-and-layout)
- [Known limits](#known-limits)

## An example

A scenario from the evaluation set:

> A research analyst selling an algo strategy wants to advertise guaranteed 3% monthly returns and show its own unverified past returns.

The service's answer, shortened. All citations are to the Research Analyst Master Circular (`15_SEBI_2026-02-06_RA-Master-Circular.pdf`), and each one in the real response also carries the quoted text.

| Section | What the answer says | Page |
| --- | --- | :---: |
| Plan | Prepare advertisement that describes the algo strategy without any guarantee or promise of a specific return. | 35 |
| Plan | Include the mandatory disclaimer that SEBI registration and NISM certification do not guarantee performance or returns. | 37 |
| Plan | Obtain prior approval for the advertisement from the SEBI-recognised supervisory body, if required, before publishing. | 36 |
| Not allowed | Advertising "guaranteed 3% monthly returns" and showing unverified past returns. Instead, advertise without a guaranteed return and show only performance verified by a PaRRVA, with the disclaimer. | 35 |
| Open question | Showing past performance only after verification by a Past Risk and Return Verification Agency. The model's quote was over the 40-word limit, so this is not stated as a rule. | |
| Open question | Avoiding superlative or exaggerated terms. The model's quote was not on the page it cited, so this is not stated as a rule. | |

The answer cost $0.0032 at list prices and used 6,455 input and 1,674 output tokens. The two open questions show the citation check at work: the model stated both as rules, the check failed them, and the service said why.

## Quick start

You need Docker with Compose, a Groq API key (the free tier is enough) and the 16 supplied documents.

```bash
git clone <this repo> compliance-planner && cd compliance-planner
cp .env.example .env              # then set GROQ_API_KEY in .env
mkdir -p data/raw                 # copy the 16 supplied PDF and Word files here
docker compose up --build         # builds the index on first start, then serves on port 8000
```

Then, in a second terminal:

```bash
curl -s localhost:8000/healthz

curl -s localhost:8000/v1/plan \
  -H 'content-type: application/json' \
  -d '{"scenario": "A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?"}'
```

> [!TIP]
> The first start reads all 16 documents and builds the search index before it accepts requests, which took about four minutes on a machine that had built the image before. A brand new machine also downloads dependencies and the embedding model, so it takes longer. Later starts reuse the index.

<details>
<summary>Running without Docker</summary>

You need Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ingest                  # builds data/index/corpus.sqlite (about two and a half minutes)
.venv/bin/serve                   # http://127.0.0.1:8000
```

</details>

## How it works

`ingest` reads the documents once. It splits them into pages, drops text that a document has struck through, and stores the pages, search chunks, a keyword index and embedding vectors in one SQLite file. A hand-written registry, `config/documents.yaml`, records which documents are in force and which replaced which, and ingest checks every link in it against the page text.

Each request then goes through five steps:

```mermaid
flowchart TD
    S[Scenario] --> A[Analyze]
    A --> R[Retrieve]
    R --> D[Draft]
    D --> V{Verify}
    V -->|all quotes found| OUT[Answer]
    V -->|some fail| P[Repair once]
    P --> V2{Verify again}
    V2 -->|pass| OUT
    V2 -->|still failing| Q[Move to open questions]
    Q --> OUT
```

| Step | Runs on | What it does |
| --- | --- | --- |
| Analyze | model | Turns the scenario into search terms and notes whether it asks about a rule that changed. If it fails, search runs on the raw scenario. |
| Retrieve | code | Combines keyword search with a small local embedding model and prefers the in-force version of a rule. Each passage is labelled with its document, page, date and status. |
| Draft | model | Writes the answer from the retrieved passages only. |
| Verify | code | Checks that each quote is 6 to 40 words and appears on the cited page. A near match is accepted only if it does not change a number or a negation. |
| Repair | model | Runs once, on the failed items only. Anything still failing becomes an open question with the reason. |

[docs/architecture.md](docs/architecture.md) explains each choice in more detail.

## Models and keys

Every model is listed in `config/models.yaml`, and nothing in the code names a model. Any model served through an OpenAI-compatible Chat Completions API or the Anthropic Messages API works. To use your own:

1. Add an entry to `config/models.yaml`:

   ```yaml
   models:
     - id: my-model
       api: openai                      # or anthropic
       base_url: https://api.example.com/v1
       api_key_env: MY_MODEL_KEY
       model: vendor-model-name
       price_per_million_tokens: {input: 0.15, output: 0.60}
       limits: {requests_per_minute: 60, tokens_per_minute: 100000}
   ```

2. Put the key in `.env` as `MY_MODEL_KEY=...`. A model whose key is missing is skipped with a warning.
3. Run `optimize` to choose a model for each step, or delete `config/selected.yaml` to use the first model in the file for every step.
4. Restart the service (`docker compose restart`; `config/` is mounted, so no rebuild is needed).

Optional fields cover daily limits, output-token limits, a shared quota between models, JSON mode and extra request parameters. Unknown fields are ignored.

The repo ships with three Groq models on the free tier, all using `GROQ_API_KEY`:

| id | Model | Price per 1M tokens (input / output) |
| --- | --- | --- |
| `small-fast` | openai/gpt-oss-20b | $0.17 / $0.36 |
| `medium` | openai/gpt-oss-120b | $0.33 / $0.71 |
| `large` | qwen/qwen3.8-27b | $0.80 / $4.00 |

Each allows 30 requests and 8,000 tokens a minute, and 1,000 requests and 200,000 tokens a day. The committed `config/selected.yaml` runs analyze on `small-fast` and draft and repair on `medium`.

> [!NOTE]
> Free tiers bill nothing, so each entry holds the provider's paid list price. All costs, caps and budgets are counted at those prices, so a reported cost is what the same calls would cost on a paid plan. On the free tier the daily token limit is the real constraint: roughly 20 to 40 answers a day per model.

## API

### `POST /v1/plan`

| Field | Meaning |
| --- | --- |
| `scenario` | The scenario in plain English, 1 to 3,000 characters. |
| `max_cost_usd` | Optional. A lower spending cap for this request. |

The response has four parts: `plan` (steps, each with why and citations), `not_allowed` (with an alternative and citations), `open_questions` (with why each is unclear) and `usage` (cost, tokens, time and the model used for each step). Send an `X-Request-ID` header to tag the request in the logs; every response carries one.

### `GET /healthz`

Reports whether the documents are indexed, whether search is hybrid or keyword only, which model runs each step, the spend so far against the total budget, and any warnings from startup.

### Errors

Every error returns an `error` object with a `type` and a readable `message`.

| Status | Type | When |
| :---: | --- | --- |
| 422 | `validation_error` | Empty or over-long scenario, bad JSON, unknown fields. |
| 402 | `budget_exceeded` | The next call would cross this request's cap. |
| 429 | `rate_limited` | Every model for a step is at its limit. Comes with `Retry-After`. |
| 503 | `total_budget_exhausted` | The total budget is spent. |
| 503 | `no_documents` | No index yet. Run ingest. |
| 503 | `all_providers_failed` | Every model on the route failed. |
| 504 | `timeout` | The request took longer than `REQUEST_TIMEOUT_S`. |
| 500 | `internal_error` | Anything else. The message never shows internals. |

Logs are one JSON object per line with the request id. They never contain a scenario, document text or key.

## Limits, budget and failures

All model calls go through one router, so these rules are applied in one place:

```mermaid
flowchart LR
    A[Reserve cost] --> B[Wait for rate limit]
    B --> C[Call the model]
    C -->|ok| D[Settle cost]
    C -->|error| E{Retry or fall back}
    E -->|retry| B
    E -->|next model| A
```

- Rate limits. Each model has per-minute and optional per-day windows for requests and tokens. A call is booked the earliest start that fits, in arrival order. If that start would come too close to the request's deadline, the request gets `429` straight away instead of waiting to fail.
- Cost caps. Before each call, the worst-case cost is reserved against the request cap and the total budget, and a call that cannot be covered is never made. Afterwards the real cost is settled. The total is saved to disk, so it survives restarts.
- Retries and fallback. Temporary errors are retried twice with backoff. A daily limit, a long wait or a reply cut off at the output limit moves on to the next model. Fallback models come from config, other providers first.

A test sends 25 requests at once through the app with scripted providers and checks that no limit is broken, fallback works, and the spend adds up exactly.

## Choosing models with optimize

```bash
.venv/bin/optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
# in Docker:
docker compose run --rm planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

Trying every combination on every scenario would use too much quota, so the search works in stages:

```mermaid
flowchart TD
    A[Baseline on 6 scenarios] --> B[Swap one model at a time]
    B --> C[Keep models close to the bar]
    C --> D[Run on all 29 scenarios, cheapest first]
    D --> E{Meets the bar?}
    E -->|yes| F[Choose the cheapest that passed]
    E -->|no| G[Keep the best and say so]
    F --> H[Write selected.yaml and reports]
    G --> H
```

It writes `reports/optimize.csv` (every run tried), `reports/optimize.md` (a summary with cost per answer before and after) and `config/selected.yaml` (the chosen model and fallbacks per step). `--budget-usd` is a hard stop, and `--max-calls` caps the number of new model calls. Replies are cached, so a run stopped by a daily limit picks up where it left off when you run the same command again.

| Exit code | Meaning |
| :---: | --- |
| 0 | Models chosen and `selected.yaml` written. |
| 2 | Configuration or argument error. |
| 3 | Stopped by a daily limit. Run it again later to resume. |
| 4 | Nothing could run within the budget. |

> [!WARNING]
> On free tiers a full search from an empty cache takes more than a day of quota. The committed run took two days and spent $0.37. To see it work quickly, add `--max-calls 20`.

## Evaluation and results

```bash
.venv/bin/evaluate --eval eval/scenarios.jsonl                 # all 29 scenarios
.venv/bin/evaluate --eval eval/scenarios.jsonl --only s01,s08  # some of them
```

`eval/scenarios.jsonl` has 29 scenarios: the assignment's 3 examples, 10 about forbidden things, 5 the documents do not settle, 5 about amended documents and 6 asking for a plan. Each lists the key points a correct answer must contain, with the supporting page and quote, and code checks every quote against the documents. A judge model scores each answer. [eval/README.md](eval/README.md) has the details.

| Measure | Meaning |
| --- | --- |
| Accuracy | Share of key points covered, in the right section, citing an expected document. |
| Hallucination rate | Share of claims with no citation, a quote not on its page, or a quote that does not support the claim. |
| Cost per answer | Pipeline cost at list prices, not counting the judge. |
| Latency | p50 and p95 answer time, not counting time spent waiting for free-tier limits. |

Final results for the chosen models on all 29 scenarios (`reports/evaluate.md`):

| Accuracy | Hallucination rate | Cost per answer | p50 / p95 |
| :---: | :---: | :---: | :---: |
| 0.51 (41 of 81 points) | 0.20 (23 of 115 claims) | $0.00281 | 5.5 s / 8.8 s |

The model search (`reports/optimize.md`) compared the most expensive setup with the cheaper one it chose:

| Setup | Accuracy | Hallucination | Cost per answer | p95 |
| --- | :---: | :---: | :---: | :---: |
| Baseline: large analyze, medium draft | 0.51 | 0.17 | $0.00303 | 28.9 s |
| Chosen: small-fast analyze, medium draft | 0.51 | 0.21 | $0.00292 | 9.5 s |

No setup reached the 0.80 bar, and `selected.yaml` says so. The two tied on accuracy, so the cheaper one was kept, which also cut p95 latency by two thirds. The service does best on forbidden actions (18 of 22 points) and worst on amended documents (3 of 11).

## Python client

A small typed client lives in `client/`:

```bash
pip install ./client
```

```python
from compliance_planner_client import PlannerClient, RateLimited

with PlannerClient("http://127.0.0.1:8000") as client:
    try:
        answer = client.plan("A broker wants to ...", max_cost_usd=0.02)
    except RateLimited as error:
        print("try again in", error.retry_after_s, "seconds")
    else:
        for step in answer.plan:
            print(step.step, step.citations[0].page)
```

There is also an `AsyncPlannerClient`. Errors are typed (`ValidationError`, `BudgetExceeded`, `RateLimited`, `Timeout`, `ServerError`). The client retries only 429, 503, 504 and failed connections, at most twice, and never retries a request that may already have run, so nothing is paid for twice.

## Tests, settings and layout

The tests use fake providers and a virtual clock, so they need no key and no network:

```bash
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

The client has its own tests: install it with `pip install "./client[dev]"` in a separate environment and run `pytest client/tests`.

Settings come from environment variables, all listed in `.env.example`. The main ones:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | | Key for the shipped models. |
| `PER_REQUEST_MAX_USD` | `0.05` | Most one request may spend. |
| `TOTAL_BUDGET_USD` | `5` | Most the service may spend in total. |
| `REQUEST_TIMEOUT_S` | `60` | Deadline for one request. |
| `CALL_TIMEOUT_S` | `30` | Deadline for one model call. |

```text
compliance-planner/
├── config/          models.yaml, documents.yaml, selected.yaml
├── prompts/         analyze, draft, repair and judge prompts
├── src/planner/
│   ├── docs/        document parsing, index, search, ingest command
│   ├── core/        settings, model config, the pipeline
│   ├── verify/      the citation check
│   ├── llm/         provider adapters, router, limiter, ledger, cache
│   ├── api/         the FastAPI app
│   ├── evaluation/  gold set, judge, measures, evaluate command
│   └── optimize/    model search and the optimize command
├── eval/            the 29 test scenarios
├── reports/         optimize and evaluate results
├── client/          the Python client
├── tests/           tests with fake providers
└── docs/            architecture notes
```

## Known limits

- The service runs as one worker, because spend and rate limits are kept in memory. Running several would need a shared store such as Redis.
- Free-tier daily limits cap the number of answers per day, and a full evaluation or search can take more than a day.
- Models are chosen and scored on the same 29 scenarios, so the numbers are probably a little better than on new ones.
- The live service checks that a quote is on the page, but not that it supports the claim; only the judge checks that, during evaluation.
- There is no OCR. Eight lines printed as images in one document were typed in by hand and are restored at ingest.
- A new circular has to be added to `data/raw/` and the registry, followed by another ingest run.
