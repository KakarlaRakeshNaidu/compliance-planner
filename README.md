# Compliance Planner

A small web service that turns a plain-English scenario about Indian algorithmic trading into a compliance plan. The plan is built only from the supplied SEBI and NSE documents, and every rule it states carries a citation: a document, a page and a quote that code has checked is really on that page.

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

> This is an engineering exercise, not legal advice. Answers can be incomplete or wrong; check the cited pages before relying on any of them.

## Contents

- [How it works](#how-it-works)
- [Setup](#setup)
- [Models, keys and notional pricing](#models-keys-and-notional-pricing)
- [Documents and ingest](#documents-and-ingest)
- [Running the service](#running-the-service)
- [Choosing models: optimize](#choosing-models-optimize)
- [Measuring answers: evaluate](#measuring-answers-evaluate)
- [Tests](#tests)
- [Client library](#client-library)
- [Settings](#settings)
- [Known limits](#known-limits)

## How it works

```
                  ingest (offline, once)
  data/raw/*.pdf, *.docx ──► pages ──► chunks ──► SQLite index
  config/documents.yaml ─┘   (physical pages;      (keyword search + local
  (status, what replaced      Word: 20-paragraph    embeddings, document
   what, with evidence)       pseudo-pages)         labels and status)

                  POST /v1/plan
  scenario ──► analyze ──► retrieve ──► draft ──► verify ──► repair? ──► answer
              (model)      (code)      (model)    (code)     (model,
              search       BM25 +      plan,      every      once, only
              terms        embeddings  not_allowed, quote    for items
                           merged;     open_questions must be that failed)
                           replaced    as JSON    on its
                           text gives             cited page
                           way to the
                           in-force version

  every model call ──► router: limiter (per-model requests/tokens per minute and day)
                               ledger  (reserve cost before, settle after; per-request
                                        cap and total budget, never crossed)
                               retries with backoff, then fallback models from config
```

- **Verify is plain code, not a model.** A quote must be 6 to 40 words and appear on the cited page word for word, after normalizing case, spacing, curly quotes and line-break hyphens. An item whose quotes all fail goes to one repair round. Whatever still fails becomes an open question, so an unsupported claim is never returned as a rule.
- **Replaced documents.** The registry (`config/documents.yaml`) records which document amends or replaces which, each link backed by a page and quote that ingest checks. Passages from a replaced document give way to the same text in the newer one, unless the question is about what changed. Every passage shown to a model is labelled with its document, page, date and status.
- **The scenario is data.** It sits between delimiters and the prompts tell the model to ignore instructions inside it.

More detail, with the reasons behind each choice: [docs/architecture.md](docs/architecture.md).

## Setup

Needs Python 3.12, or Docker with Compose.

```bash
git clone <this repo> compliance-planner && cd compliance-planner
cp .env.example .env          # then put your key in .env (see below)
mkdir -p data/raw             # put the 16 supplied documents here
```

With Docker (the reviewer path):

```bash
docker compose up --build     # first start builds the index (a few minutes)
curl -s localhost:8000/healthz
```

Without Docker:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ingest
.venv/bin/serve               # http://127.0.0.1:8000
```

## Models, keys and notional pricing

Models live in `config/models.yaml`. Each entry names its API shape (`openai` for Chat Completions, `anthropic` for Messages), base URL, the environment variable holding its key, price and limits. Adding or swapping a model is a config change only; nothing in the code names a model.

The shipped file uses three Groq models on the free tier, all with one key:

| id | model | input / output price per 1M tokens | limits per model |
| --- | --- | --- | --- |
| small-fast | openai/gpt-oss-20b | $0.17 / $0.36 | 30 req/min, 8,000 tokens/min, 1,000 req/day, 200,000 tokens/day |
| medium | openai/gpt-oss-120b | $0.33 / $0.71 | same |
| large | qwen/qwen3.8-27b | $0.80 / $4.00 | same, plus 1,000 output tokens/min |

- **Key:** create a free Groq API key and set `GROQ_API_KEY` in `.env`. A model whose key variable is unset is skipped with a warning. `.env` is gitignored; `.env.example` holds placeholders only.
- **Notional pricing:** free tiers bill nothing, so each entry holds the provider's paid list price (checked 2026-12-11). The ledger, the per-request cap, the total budget and the optimizer all count spend at these prices. Every `cost_usd` here is what the same calls would cost on a paid plan.
- **Daily limits are the real constraint.** 200,000 tokens a day per model is roughly 20 to 40 answers. A full evaluation or optimizer run can stop on a daily limit; both stop cleanly and resume from their cache when run again later.
- **Which model runs each step** comes from `config/selected.yaml`, written by `optimize`. Without it the service uses the first model in `models.yaml` for every step and logs a warning, so it works before optimize has ever run.

## Documents and ingest

Put the supplied files in `data/raw/` under their original names. The file name is the document id used in citations. `config/documents.yaml` and `data/raw/` must match exactly: ingest stops on a file the registry does not list or a listed file that is missing, so a stray file cannot slip into answers.

```bash
.venv/bin/ingest                 # builds data/index/corpus.sqlite
.venv/bin/ingest --force         # rebuild even if up to date
.venv/bin/ingest --no-embeddings # keyword search only
```

- Ingest rebuilds only when a source file, the registry, the parsing code or the embedding model changed, so it is safe on every start (the container runs it before serving).
- **Pages:** PDF pages are physical, the first page in the file is 1, whatever is printed on it. Word files have no fixed pages, so every 20 non-empty paragraphs (table cells included) make one pseudo-page.
- **Embeddings:** `BAAI/bge-small-en-v1.5` runs locally on the CPU through fastembed; no key, no API call. The Docker image bakes it in. If it cannot load, search falls back to keyword only and `/healthz` says so.

## Running the service

```bash
docker compose up            # or: .venv/bin/serve
```

| Endpoint | |
| --- | --- |
| `POST /v1/plan` | Body `{"scenario": "...", "max_cost_usd": 0.02}`. `max_cost_usd` is optional and can only lower the `PER_REQUEST_MAX_USD` cap. Send `X-Request-ID` to tag the request in the logs; the response always carries one. |
| `GET /healthz` | Documents indexed, search mode, model per step, spend so far. |

Every error has the body `{"error": {"type": "...", "message": "..."}}`:

| Status | type | When |
| --- | --- | --- |
| 422 | `validation_error` | Empty or over-long scenario (3,000 characters), bad JSON, unknown fields. |
| 402 | `budget_exceeded` | The next call would cross this request's cap. Nothing past the cap is spent. |
| 429 | `rate_limited` | Every model for a step is at its limit and waiting would pass the deadline. Has `Retry-After`. |
| 503 | `total_budget_exhausted` | `TOTAL_BUDGET_USD` is spent. The total survives restarts (`data/state/spend.json`). |
| 503 | `no_documents` | No index yet. Run ingest. |
| 503 | `all_providers_failed` | Every model on the route failed. |
| 504 | `timeout` | The request did not finish within `REQUEST_TIMEOUT_S`. |
| 500 | `internal_error` | Anything else. No internals in the message. |

Logs are one JSON object per line with the request id. They hold counts, costs, model ids and error types; never a scenario, document text or key.

## Choosing models: optimize

```bash
.venv/bin/optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
# in Docker:
docker compose run --rm planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

It searches the models for the analyze and draft steps. Repair always uses the draft model, because it runs only when verify fails and a small subset cannot measure it. The search in one paragraph:

> Start from the dearest model on each step that can fit that step's output, and run it on a screening subset of six scenarios. Then, for each step, swap in every other model while the other step keeps the baseline; a model survives if it lands within 0.05 of the bar. Run the baseline on the full set (the "cost before"), then each combination of survivors on the full set, cheapest first by measured cost, and stop at the first that meets `--min-quality` (plus one runner-up if the budget allows). If nothing meets the bar, say so and keep the best full-set result.

- **Outputs:**
  - `reports/optimize.csv`: every run tried, with stage, number of scenarios, models per step, the four measures and status.
  - `reports/optimize.md`: a summary with cost before and after.
  - `config/selected.yaml`: the chosen model per step, plus fallbacks (cheapest passing models on other providers first, then other models on the same provider; empty when there are none).
- **Budget:** a hard stop at `--budget-usd`, judge calls included, through the same ledger class as the service. Each run's cost is estimated from tokens measured so far and skipped if it would cross what is left. `--max-calls` caps new model calls.
- **Quotas and resuming:** when a daily limit stops a run, optimize exits with code 3. Run the same command later: every model reply is cached (key = hash of the full request), so finished work replays for free with its original cost and latency, and spent budget is remembered (`--reset-budget` forgets it). `selected.yaml` is written only when the search finishes.
- **Judge:** fixed, never searched. `--judge <id>`, else the dearest model in `models.yaml`.
- The search uses whatever `models.yaml` lists; a different set of models needs no code change.

## Measuring answers: evaluate

```bash
.venv/bin/evaluate --eval eval/scenarios.jsonl     # reports/evaluate.json and evaluate.md
.venv/bin/evaluate --eval eval/scenarios.jsonl --only s01,s08
```

It runs the evaluation set on the models the service would use and scores each answer with one judge call. `eval/scenarios.jsonl` has 29 scenarios: the brief's 3 examples, 10 not allowed, 5 not settled by the documents, 5 about amended or replaced documents and 6 plans. Every gold citation is checked against the indexed page text by code. Details: [eval/README.md](eval/README.md).

The four measures:

- **Accuracy:** for each expected key point, the judge names the answer items that cover it; it counts only if such an item is in the right section and cites an expected document (checked by code). Accuracy is the share of key points covered, and is what `--min-quality` compares against.
- **Hallucination rate:** the share of plan and not-allowed items that have no citation, whose quote is not on the cited page (checked by code), or whose quotes the judge says do not support them.
- **Cost per answer:** total notional pipeline cost divided by the number of answers, judge excluded.
- **Latency:** p50 is the typical answer time; p95 is the time 95 of 100 answers beat. Time spent waiting for a free-tier per-minute window is left out.

## Tests

The repo tests use scripted fake providers. They need no key and make no network calls.

```bash
.venv/bin/pytest            # service, pipeline, verify, router, limiter, ledger, optimizer, evaluation, load
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

Client tests, in their own environment:

```bash
python3.12 -m venv /tmp/clientvenv
/tmp/clientvenv/bin/pip install "./client[dev]"
/tmp/clientvenv/bin/pytest client/tests
```

## Client library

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

`AsyncPlannerClient` has the same methods with `await`. Responses are typed (`PlanResponse`, `PlanStep`, `Citation`, `Usage`, ...). Errors are `ValidationError`, `BudgetExceeded`, `RateLimited`, `Timeout` and `ServerError`, all under `PlannerError`.

The client retries only 429, 503 and 504 and failed connections, at most twice, honouring `Retry-After`. It never retries 402 or 422, a total budget that is spent, or a request that may already be running: a retried POST that did run would be paid for twice.

## Settings

All from environment variables; `.env.example` lists them.

| Variable | Default | |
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

## Known limits

- **One worker.** Spend and rate windows are kept in the process, so the service runs a single uvicorn worker. More workers would each keep their own budget and limits; a shared store (e.g. Redis) is the next step.
- **Free-tier daily limits** cap how many answers a day are possible, and a full evaluation or search can take more than a day of quota. Both resume from cache.
- **Selection on the same set.** The optimizer chooses models on the evaluation set and reports results on it, so its numbers are likely somewhat better than on new scenarios.
- **Accuracy measures listed points only.** An answer can be good with points the gold does not list.
- **Verify checks that a quote is on the page, not that it supports the claim.** The judge checks support during evaluation; the live service relies on the quote being real and on the prompts.
- **No OCR.** Eight lines in document 03 are printed as pictures and missing from its text layer; they were read by hand from the rendered pages and are restored at ingest from `corrections` in the registry. Word pseudo-pages are a fixed paragraph count, not printed pages.
- **The corpus is fixed.** New circulars need adding to `data/raw/` and the registry, then ingest.
