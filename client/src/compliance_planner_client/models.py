"""Request and response shapes of POST /v1/plan.

Unknown fields in a response are ignored, so a newer server does not break
an older client.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Reply(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: str = Field(min_length=1)
    max_cost_usd: float | None = Field(default=None, gt=0)


class Citation(_Reply):
    document: str
    page: int
    quote: str


class PlanStep(_Reply):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(_Reply):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(_Reply):
    question: str
    why_unclear: str


class ModelUsed(_Reply):
    step: str
    model: str


class Usage(_Reply):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[ModelUsed]


class PlanResponse(_Reply):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage


class ErrorDetail(_Reply):
    type: str
    message: str


class ErrorBody(_Reply):
    error: ErrorDetail
