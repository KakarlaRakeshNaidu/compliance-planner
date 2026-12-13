"""One exception per kind of failure, all under PlannerError.

ValidationError   422  the request was refused as sent; fix it, do not retry
BudgetExceeded    402  this request's cost cap would be crossed
                  503  total_budget_exhausted: the service's whole budget is spent
RateLimited       429  every model is at its limit; retry_after_s says when to retry
Timeout           504  the service ran out of time, or the client stopped waiting
ServerError       500, 503 and anything else, including no connection
"""

from __future__ import annotations


class PlannerError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        type: str = "unknown",
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        # The server's error type, e.g. "rate_limited"; "connection_error" when
        # the server could not be reached.
        self.type = type
        # Matches the server's log lines for this request.
        self.request_id = request_id

    def __str__(self) -> str:
        where = f"{self.status} {self.type}" if self.status else self.type
        return f"{where}: {self.message}"


class ValidationError(PlannerError):
    pass


class BudgetExceeded(PlannerError):
    pass


class RateLimited(PlannerError):
    def __init__(
        self, message: str, *, retry_after_s: float | None = None, **kwargs: object
    ) -> None:
        super().__init__(message, **kwargs)  # type: ignore[arg-type]
        self.retry_after_s = retry_after_s


class Timeout(PlannerError):
    pass


class ServerError(PlannerError):
    pass
