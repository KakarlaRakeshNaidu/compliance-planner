"""Typed client for the Compliance Planner API.

from compliance_planner_client import PlannerClient

with PlannerClient("http://127.0.0.1:8000") as client:
    answer = client.plan("A broker wants to ...", max_cost_usd=0.02)
    for step in answer.plan:
        print(step.step, step.citations[0].document)
"""

from compliance_planner_client.client import AsyncPlannerClient, PlannerClient
from compliance_planner_client.errors import (
    BudgetExceeded,
    PlannerError,
    RateLimited,
    ServerError,
    Timeout,
    ValidationError,
)
from compliance_planner_client.models import (
    Citation,
    ModelUsed,
    NotAllowed,
    OpenQuestion,
    PlanRequest,
    PlanResponse,
    PlanStep,
    Usage,
)

__all__ = [
    "AsyncPlannerClient",
    "BudgetExceeded",
    "Citation",
    "ModelUsed",
    "NotAllowed",
    "OpenQuestion",
    "PlanRequest",
    "PlanResponse",
    "PlanStep",
    "PlannerClient",
    "PlannerError",
    "RateLimited",
    "ServerError",
    "Timeout",
    "Usage",
    "ValidationError",
]
