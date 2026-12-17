# Compliance Planner

Compliance Planner is a web service that helps a business plan algorithmic trading work in India within the rules. You describe what you want to do in plain English. The service answers with three things: the steps and conditions you need to meet, anything the rules forbid along with the nearest allowed alternative, and the points the rules leave open. It uses only the 16 SEBI and NSE documents supplied with the assignment.

Every rule in an answer cites a document, a page and a short quote. The model never writes a quote: it names a clause by number, and code copies the clause's own words. Before the answer goes out, code checks that each quote is on its page and that the sentence above it says no more than the quote does. A claim that fails is rewritten once, and left out if it still fails. Where a later circular changed a rule, the answer gives the new rule and names both documents. The answers are an engineering exercise, not legal advice, so check the cited pages before relying on one.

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

One of the assignment's own scenarios:

> A fintech app with no SEBI registration wants to place orders for its users through a broker's API using one shared API key. Is this possible, and if not, what is the nearest compliant setup?

The service's answer, shortened. In the real response every row also carries the quoted text, and a `why` with the document's date and what it replaced.

| Section | What the answer says | Cited |
| --- | --- | --- |
| Not allowed | Using a single shared API key for multiple users. Instead, give each client a distinct vendor-client-specific API key and a whitelisted static IP. | 11 p46, 01 p3 |
| Plan | The fintech app must be empanelled as an algo provider with the exchange before it can place orders through the broker's API. | 03 p4 |
| Plan | The broker acts as the principal and the app as its agent. | 11 p40, 01 p2 |
| Plan | The broker must whitelist a static IP for the app. | 11 p41, 11 p46 |
| Plan | Access to the API must use two-factor authentication. | 11 p46, 11 p47 |
| Plan | Orders are routed through the broker's system, and the broker stays fully responsible and liable for them. | 11 p45, 11 p46 |
| Plan | The broker must do due diligence on the app before onboarding it. | 11 p47 |

11 is NSE's 2026 consolidated circular, 03 NSE's implementation standards and 01 SEBI's framework for retail algo trading. The draft had left out the due diligence step; verify noticed that a main rule was missing and the repair step added it. The answer cost $0.0021 at list prices.

## Quick start

You need Docker with Compose and a Groq API key (the free tier is enough). The 16 supplied documents are in the repo, in `data/raw/`.

```bash
git clone <this repo> compliance-planner && cd compliance-planner
cp .env.example .env              # then set GROQ_API_KEY in .env
docker compose up                 # builds on the first run, then serves on port 8000
```

Then, in a second terminal:

```bash
curl -s localhost:8000/healthz

curl -s localhost:8000/v1/plan \
  -H 'content-type: application/json' \
  -d '{"scenario": "A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?"}'
```

> [!TIP]
> The first build downloads the dependencies and the embedding model and indexes the 16 documents inside the image, which took about five minutes here. After that the service starts in a few seconds.

<details>
<summary>Running without Docker</summary>

You need Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ingest                  # builds data/index/corpus.sqlite (a few minutes)
.venv/bin/serve                   # http://127.0.0.1:8000
```

</details>

## How it works

`ingest` reads the documents once. It drops text that a document has struck through, splits the pages into single clauses, and stores the pages, the clauses, a keyword index and embedding vectors in one SQLite file. Two hand-written files guide it, and ingest stops if either points at text that is not on the page it names:

- `config/documents.yaml` records which documents are in force, which clauses a later document rewrote, and where two documents in force disagree.
- `config/topics.yaml` is an obligation register. It lists 27 topics, such as "API access" or "black-box strategies", and for each one the clauses that decide it. A scenario rarely names every rule that applies to it (nobody asks about the daily logout), so search alone misses them.

Each request then goes through five steps:

```mermaid
flowchart TD
    S[Scenario] --> A[Analyze]
    A --> R[Retrieve]
    R --> D[Draft]
    D --> V{Verify}
    V -->|nothing in doubt| OUT[Answer]
    V -->|doubts or gaps| P[Repair once]
    P --> V2{Verify again}
    V2 -->|proved| OUT
    V2 -->|still not proved| L[Left out and logged]
    L --> OUT
```

| Step | Runs on | What it does |
| --- | --- | --- |
| Analyze | model | Picks the topics the scenario touches, at most five. If it fails or hangs, search picks them instead. |
| Retrieve | code | Takes the clauses of those topics, then fills the remaining space with keyword and embedding search. An old clause is swapped for the one that replaced it, and a rule repeated in several documents is shown once, from the newest. |
| Draft | model | Writes the answer from the numbered clauses and cites them by number. |
| Verify | code | Checks each quote against its page, and each sentence against its quotes: numbers, wording, and who the duty is on. It also notes main rules the draft left out, and looks up every open question in the documents once more. |
| Repair | model | Runs once, only on what verify doubted, with the clauses that could settle it. An open question the documents do answer becomes a plan step. |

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

Those fields are all a model needs. The service asks for up to 8,000 output tokens per answer, so models that think before they answer have room to finish, and it learns a model's own limits from its first refusal: a smaller output cap, or the `max_completion_tokens` name some models require. Optional fields cover daily limits, output-token limits, `max_output_tokens`, a shared quota between models, JSON mode and extra request parameters. Unknown fields are ignored.

The repo ships with three Groq models on the free tier, all using `GROQ_API_KEY`:

| id | Model | Price per 1M tokens (input / output) |
| --- | --- | --- |
| `small-fast` | openai/gpt-oss-20b | $0.17 / $0.36 |
| `medium` | openai/gpt-oss-120b | $0.33 / $0.71 |
| `large` | qwen/qwen3.8-27b | $0.80 / $4.00 |

Each allows 10 requests and 8,000 tokens a minute, and 100 requests and 200,000 tokens a day (checked 17 December 2026). The committed `config/selected.yaml` runs analyze on `small-fast` and draft and repair on `medium`.

> [!NOTE]
> Free tiers bill nothing, so each entry holds the provider's paid list price. All costs, caps and budgets are counted at those prices, so a reported cost is what the same calls would cost on a paid plan. On the free tier the daily token limit is the real constraint: about 30 answers a day per model.

## API

### `POST /v1/plan`

| Field | Meaning |
| --- | --- |
| `scenario` | The scenario in plain English, 1 to 3,000 characters. |
| `max_cost_usd` | Optional. A lower spending cap for this request. |

The response has four parts: `plan` (steps, each with citations and a `why` that names the document, its date and what it replaced), `not_allowed` (with an alternative and citations), `open_questions` (with why each is unclear) and `usage` (cost, tokens, time and the model used for each step). Send an `X-Request-ID` header to tag the request in the logs; every response carries one.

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
| 503 | `no_models` | No model in `config/models.yaml` has its key set. |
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

- Rate limits. Each model has per-minute and optional per-day windows for requests and tokens. A call holds room for its longest possible reply and gives back what it did not use as soon as it ends. Waiting requests are served by deadline, on whichever model of the step has room first. A request that cannot be served in time gets `429` with `Retry-After`.
- Cost caps. Before each call, the worst-case cost is reserved against the request cap and the total budget, and a call that cannot be covered is never made. Afterwards the real cost is settled. The total is saved to disk, so it survives restarts.
- Hanging and failing models. A call may use only a share of the request's time, so a model that hangs leaves time for the next one, and other requests then avoid it for 30 seconds. Temporary errors go to the next model first and are retried with backoff only when every model has failed. A spent daily limit or a reply cut off at the output limit also moves on.

### Load test

`tools/burst.py` starts the real service with default settings and sends it 25 different scenarios at the same moment. The model provider is a small local server that speaks both APIs, takes a few seconds per reply, and refuses and counts any call over the example limits in the brief (60 requests and 100,000 tokens a minute for each model).

```bash
.venv/bin/python tools/burst.py          # two healthy models
.venv/bin/python tools/burst.py --hang   # the first model never answers
```

| Run | Answered | Median / slowest | Calls over a limit |
| --- | :---: | :---: | :---: |
| Two healthy models | 25 of 25 | 19 s / 73 s | 0 |
| First model hangs on every call | 25 of 25 | 72 s / 137 s | 0 |

Every request has to finish within `REQUEST_TIMEOUT_S`, 180 seconds by default. Groq's free tier cannot serve such a burst: 8,000 tokens a minute is about one answer a minute per model, so most of the 25 would get `429`. Add a second provider or a paid key for that kind of load.

## Choosing models with optimize

```bash
.venv/bin/optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
# in Docker:
docker compose run --rm planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

Trying every combination on every scenario would use too much quota, so the search works in stages:

```mermaid
flowchart TD
    A[Dearest pair on 6 scenarios] --> B[Swap one model at a time]
    B --> C[Keep pairs close to the bar]
    C --> D[Run on all 29 scenarios, cheapest first]
    D --> E{Meets the bar?}
    E -->|yes| F[Choose the first that passes]
    E -->|no| G[Keep the best and say so]
    F --> H[Run the baseline in full to compare]
    H --> I[Write selected.yaml and reports]
    G --> I
```

The judge never drafts while another model can, because it would be grading its own answers. It writes `reports/optimize.csv` (every run tried), `reports/optimize.md` (a summary with cost per answer before and after) and `config/selected.yaml` (the chosen model and fallbacks per step). `--budget-usd` is a hard stop, and `--max-calls` caps the number of new model calls. `--no-compare` skips the full run of the baseline once a choice is made; the committed run used it with `--margin 0.02`, because the free tier had no quota left that day for the dearest models. Replies are cached, and a run stopped by a daily limit is skipped, so running the same command again later fills in only what is missing.

| Exit code | Meaning |
| :---: | --- |
| 0 | Models chosen and `selected.yaml` written. |
| 2 | Configuration or argument error. |
| 3 | A daily limit stopped a run and nothing else met the bar. Run it again later to resume. |
| 4 | Nothing could run within the budget. |

With exit code 3 or 4 the run's table goes to `reports/optimize.partial.csv` and `.md`, and the committed reports and `selected.yaml` are left as they were.

> [!WARNING]
> On free tiers a full search from an empty cache takes more than a day of quota. `--max-calls` counts up to 4 calls per scenario, so a cap below 24 cannot run even one 6-scenario screen.

## Evaluation and results

```bash
.venv/bin/evaluate --eval eval/scenarios.jsonl                 # all 29 scenarios
.venv/bin/evaluate --eval eval/scenarios.jsonl --only s01,s08 --out /tmp/sample.json  # some of them, without replacing reports/
```

`eval/scenarios.jsonl` has 29 scenarios: the assignment's 3 examples, 10 about forbidden things, 5 the documents do not settle, 5 about amended documents and 6 asking for a plan. Each lists the key points a correct answer must contain, with the supporting page and quote, and code checks every quote against the documents. A judge model scores each answer. [eval/README.md](eval/README.md) has the details.

| Exit code | Meaning |
| :---: | --- |
| 0 | Every scenario answered and scored, and the reports written. |
| 2 | Configuration or argument error. |
| 3 | A daily limit or the budget stopped the run. Run it again later to resume from the cache. The partial report goes to `reports/evaluate.partial.json` and `.md`, and the last full report is kept. |

| Measure | Meaning |
| --- | --- |
| Accuracy | Share of key points covered, in the right section, citing a document in force that states the same rule. |
| Hallucination rate | Share of claims with no citation, a quote not on its page, or a quote that does not support the claim. |
| Cost per answer | Pipeline cost at list prices, not counting the judge. |
| Latency | p50 and p95 answer time, not counting time spent waiting for free-tier limits. |

Results for the chosen models on all 29 scenarios (`reports/evaluate.md`; strict accuracy is `accuracy_expected_documents_only` in `reports/evaluate.json`):

| Accuracy | Strict accuracy | Hallucination rate | Cost per answer | p50 / p95 |
| :---: | :---: | :---: | :---: | :---: |
| 0.94 (77 of 82 points) | 0.88 | 0.03 (7 of 256 claims) | $0.00216 | 3.3 s / 5.7 s |

Strict accuracy counts only the documents the gold set names. By kind: the brief's examples 16 of 16, not allowed 22 of 22, not settled 15 of 16, amended documents 8 of 11, plans 16 of 17. The previous version of the service scored 0.51 and 0.20 on the same scenarios (81 key points then, 82 now).

The model search (`reports/optimize.md`):

| Stage | Scenarios | Analyze | Draft | Accuracy | Hallucination | Cost per answer | p50 / p95 | Status |
| --- | :---: | --- | --- | :---: | :---: | :---: | :---: | --- |
| screen | 6 | large | medium |  |  |  |  | stopped at the judge's daily limit |
| screen | 6 | small-fast | medium | 0.91 | 0.00 | $0.00217 | 3.1 s / 5.6 s | ran |
| screen | 6 | medium | medium |  |  |  |  | stopped at medium's daily limit |
| screen | 6 | large | small-fast | 0.77 | 0.07 | $0.00178 | 2.6 s / 6.2 s | ran |
| full | 29 | small-fast | medium | 0.94 | 0.03 | $0.00216 | 3.3 s / 5.6 s | ran |

Free-tier daily limits stopped some runs; they are marked and can be finished by running the same command again. The scores come from the same 29 scenarios the prompts, checks and register were improved on, so new scenarios will score lower.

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
| `PER_REQUEST_MAX_USD` | `0.50` | Most one request may spend. |
| `TOTAL_BUDGET_USD` | `5` | Most the service may spend in total. |
| `REQUEST_TIMEOUT_S` | `180` | Deadline for one request. |
| `CALL_TIMEOUT_S` | `90` | The longest one model call may take. |

```text
compliance-planner/
├── config/          models.yaml, selected.yaml, documents.yaml, topics.yaml
├── data/raw/        the 16 supplied documents
├── prompts/         analyze, draft, repair and judge prompts
├── src/planner/
│   ├── docs/        document parsing, index, search, ingest command
│   ├── core/        settings, model config, the pipeline
│   ├── verify/      the citation and support checks
│   ├── llm/         provider adapters, router, limiter, ledger, cache
│   ├── api/         the FastAPI app
│   ├── evaluation/  gold set, judge, measures, evaluate command
│   └── optimize/    model search and the optimize command
├── eval/            the 29 test scenarios
├── reports/         optimize and evaluate results
├── client/          the Python client
├── tools/           the load test
├── tests/           tests with fake providers
└── docs/            architecture notes
```

## Known limits

- The service runs as one worker, because spend and rate limits are kept in memory. Running several would need a shared store such as Redis.
- Free-tier daily limits cap the number of answers per day, and a full evaluation or search can take more than a day.
- Models are chosen and scored on the same 29 scenarios, so the numbers are probably a little better than on new ones.
- The support check reads numbers, wording and parties, not meaning. A sentence can pass it and still stretch its quote a little, which is what the remaining hallucination rate measures.
- The obligation register was written by hand, with the evaluation scenarios already known. It covers the subjects of these 16 documents; a scenario outside its topics falls back to search.
- There is no OCR. Eight lines printed as images in one document were typed in by hand and are restored at ingest.
- A new circular has to be added to `data/raw/`, `documents.yaml` and `topics.yaml`, followed by another ingest run or image build.
