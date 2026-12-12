"""GET /healthz and POST /v1/plan."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from planner.api.errors import classify, error_response
from planner.api.schemas import ErrorBody, PlanRequest, PlanResponse
from planner.api.service import Service
from planner.core.pipeline import PlanOutcome
from planner.llm.router import AllModelsFailed

log = logging.getLogger(__name__)

router = APIRouter()

_ERRORS: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorBody} for status in (402, 422, 429, 500, 503, 504)
}


@router.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    service: Service = request.app.state.service
    return service.health()


@router.post("/v1/plan", response_model=PlanResponse, responses=_ERRORS)
async def plan(body: PlanRequest, request: Request) -> PlanResponse | JSONResponse:
    service: Service = request.app.state.service
    try:
        outcome = await service.plan(body.scenario, body.max_cost_usd)
    except Exception as error:
        api_error = classify(error)
        fields = {
            "status": api_error.status,
            "error_type": api_error.kind,
            "error_class": type(error).__name__,
        }
        if isinstance(error, AllModelsFailed):
            # Provider messages are scrubbed of keys by the adapters.
            fields["model_errors"] = [str(e) for e in error.errors]
        if api_error.status == 500:
            log.error("plan failed", extra={"fields": fields}, exc_info=error)
        else:
            log.warning("plan failed", extra={"fields": fields})
        return error_response(api_error)
    log.info("plan answered", extra={"fields": _summary(outcome)})
    return outcome.response


def _summary(outcome: PlanOutcome) -> dict[str, Any]:
    response = outcome.response
    return {
        "cost_usd": response.usage.cost_usd,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "models": {m.step: m.model for m in response.usage.models},
        "plan": len(response.plan),
        "not_allowed": len(response.not_allowed),
        "open_questions": len(response.open_questions),
        "passages": len(outcome.passages),
        "repaired": outcome.repaired,
        "citations_checked": outcome.citations_checked,
        "citations_failed": outcome.citations_failed,
    }
