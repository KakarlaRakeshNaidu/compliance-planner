"""Request and response shapes of POST /v1/plan, exactly as the brief gives them.

The draft step's reply is parsed into `Answer`, the same three lists without
usage, so what the model returns and what the API returns cannot drift apart.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# About 500 words: room for a detailed scenario, not for pasting documents in.
# It also keeps a full draft prompt inside an 8,000 tokens-per-minute window.
MAX_SCENARIO_CHARS = 3000


class _Shape(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlanRequest(_Shape):
    scenario: str = Field(min_length=1, max_length=MAX_SCENARIO_CHARS)
    max_cost_usd: float | None = Field(default=None, gt=0)


class Citation(_Shape):
    document: str
    page: int = Field(ge=1)
    quote: str


class PlanStep(_Shape):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(_Shape):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(_Shape):
    question: str
    why_unclear: str


class Answer(_Shape):
    plan: list[PlanStep] = []
    not_allowed: list[NotAllowed] = []
    open_questions: list[OpenQuestion] = []


class ModelUsed(_Shape):
    step: str
    model: str


class Usage(_Shape):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[ModelUsed]


class PlanResponse(Answer):
    usage: Usage


class ErrorDetail(_Shape):
    type: str
    message: str


class ErrorBody(_Shape):
    error: ErrorDetail
