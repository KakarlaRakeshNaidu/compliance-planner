"""Turn every failure into one status code and one body: {"error": {"type", "message"}}.

Messages say what went wrong and what to do about it. They never repeat the
scenario, document text or anything a provider sent back.
"""

from __future__ import annotations

import math

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from planner.api.schemas import ErrorBody, ErrorDetail
from planner.core.pipeline import ModelOutputInvalid
from planner.docs.retrieve import IndexMissing
from planner.llm.ledger import BudgetExceeded
from planner.llm.router import AllModelsFailed, DeadlineExceeded

# Used when every model is rate limited but no provider said for how long:
# per-minute windows are the usual cause.
DEFAULT_RETRY_AFTER_S = 60


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        kind: str,
        message: str,
        *,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.message = message
        self.retry_after_s = retry_after_s


def classify(error: BaseException) -> ApiError:
    """The status and error type for anything a plan request can raise."""
    match error:
        case ApiError():
            return error
        case BudgetExceeded(scope="request"):
            return ApiError(
                402,
                "budget_exceeded",
                "the next model call would cross this request's cost cap "
                "(max_cost_usd, or PER_REQUEST_MAX_USD if lower); nothing was "
                "spent past it",
            )
        case BudgetExceeded():
            return ApiError(
                503,
                "total_budget_exhausted",
                "the service has used its total budget (TOTAL_BUDGET_USD)",
            )
        case IndexMissing():
            return ApiError(
                503, "no_documents", "no documents are indexed yet; run ingest"
            )
        case DeadlineExceeded() | TimeoutError():
            return ApiError(
                504, "timeout", "the plan did not finish within REQUEST_TIMEOUT_S"
            )
        case AllModelsFailed() if error.rate_limited:
            return ApiError(
                429,
                "rate_limited",
                f"every model for the {error.step} step is at its rate limit; "
                "retry after the given time",
                retry_after_s=error.retry_after_s,
            )
        case AllModelsFailed():
            return ApiError(
                503,
                "all_providers_failed",
                f"every model for the {error.step} step failed "
                f"({', '.join(error.tried)})",
            )
        case ModelOutputInvalid():
            return ApiError(
                500,
                "internal_error",
                "the model's answer could not be read, even after one retry",
            )
        case _:
            return ApiError(
                500,
                "internal_error",
                "unexpected error; the service log has details under this request id",
            )


def error_response(error: ApiError) -> JSONResponse:
    body = ErrorBody(error=ErrorDetail(type=error.kind, message=error.message))
    headers = {}
    if error.status == 429:
        wait = error.retry_after_s or DEFAULT_RETRY_AFTER_S
        headers["Retry-After"] = str(max(1, math.ceil(wait)))
    return JSONResponse(body.model_dump(), status_code=error.status, headers=headers)


def validation_message(error: RequestValidationError) -> str:
    """Where the body is wrong and why, without echoing the value sent."""
    first = error.errors()[0]
    where = ".".join(str(part) for part in first["loc"] if part != "body")
    return f"{where or 'body'}: {first['msg']}"


_HTTP_TYPES = {404: "not_found", 405: "method_not_allowed"}


def install(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        return error_response(
            ApiError(422, "validation_error", validation_message(error))
        )

    @app.exception_handler(HTTPException)
    async def _http(_: Request, error: HTTPException) -> JSONResponse:
        kind = _HTTP_TYPES.get(error.status_code, "http_error")
        return error_response(ApiError(error.status_code, kind, str(error.detail)))
