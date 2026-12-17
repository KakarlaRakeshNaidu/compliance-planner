"""Everything a served request needs, built once per process.

There is one ledger and one limiter per process, so the service runs a single
worker: a second worker would keep its own spend and its own rate windows.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from planner.api.errors import ApiError
from planner.core.config import STEPS, Routing, load_routes
from planner.core.pipeline import PlanOutcome, Planner
from planner.core.settings import Settings
from planner.core.steps import Prompts
from planner.docs.embed import Embedder, load_embedder
from planner.docs.index import read_meta
from planner.docs.retrieve import IndexMissing, Retriever
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.providers import provider_for
from planner.llm.router import Router
from planner.verify.citations import Verifier

log = logging.getLogger(__name__)

# The pipeline stops itself at REQUEST_TIMEOUT_S. This margin only matters if a
# step ever ignores that deadline: the request is cut off shortly after it.
DEADLINE_MARGIN_S = 5.0


class Service:
    def __init__(
        self,
        settings: Settings,
        routing: Routing,
        router: Router,
        ledger: Ledger,
        prompts: Prompts,
        embedder: Embedder | None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.routing = routing
        self.router = router
        self.ledger = ledger
        self.prompts = prompts
        self.embedder = embedder
        self.clock = clock
        self._planner: Planner | None = None
        self._keyword_only = True
        self.load_documents()

    def load_documents(self) -> bool:
        """Open the index. Without one the service runs and answers 503 no_documents."""
        try:
            retriever = Retriever(self.settings.index_path, self.embedder)
        except IndexMissing:
            log.warning(
                "no documents indexed",
                extra={"fields": {"index": str(self.settings.index_path)}},
            )
            return False
        self._planner = Planner(
            self.router,
            retriever,
            Verifier.from_index(self.settings.index_path),
            self.prompts,
            context_tokens=self.settings.draft_context_tokens,
            clock=self.clock,
        )
        self._keyword_only = retriever.keyword_only
        return True

    async def plan(self, scenario: str, max_cost_usd: float | None) -> PlanOutcome:
        # An index built after startup (ingest run separately) is picked up here.
        if self._planner is None:
            self.load_documents()
        planner = self._planner
        if planner is None:
            raise IndexMissing(f"no index at {self.settings.index_path}")
        budget = self.ledger.open_request(self.settings.request_cap_usd(max_cost_usd))
        timeout = self.settings.request_timeout_s
        async with asyncio.timeout(timeout + DEADLINE_MARGIN_S):
            return await planner.plan(scenario, budget, self.clock() + timeout)

    def health(self) -> dict[str, Any]:
        meta = read_meta(self.settings.index_path)
        indexed = self._planner is not None and bool(meta)
        return {
            "status": "ok" if indexed else "no_documents",
            "documents": {
                "indexed": indexed,
                "pages": int(meta.get("pages", 0)),
                "chunks": int(meta.get("chunks", 0)),
                "search": "keyword" if self._keyword_only else "hybrid",
            },
            "models": {step: self.routing.routes[step].model for step in STEPS},
            "budget": {
                "spent_usd": round(self.ledger.committed_usd, 6),
                "total_usd": self.settings.total_budget_usd,
            },
            "warnings": self.routing.warnings,
        }


class WithoutModels:
    """Stands in for the service until a model has a key, so that a container
    started without one says what is missing instead of stopping."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    async def plan(self, scenario: str, max_cost_usd: float | None) -> PlanOutcome:
        raise ApiError(503, "no_models", f"{self.reason}; set one and restart")

    def health(self) -> dict[str, Any]:
        return {"status": "no_models", "warnings": [self.reason]}


def build_service(
    settings: Settings, env: dict[str, str], client: httpx.AsyncClient
) -> Service:
    routing = load_routes(settings.models_path, settings.selected_path, env)
    for warning in routing.warnings:
        log.warning(warning)
    providers = {
        entry.id: provider_for(entry, env[entry.api_key_env], client)
        for entry in routing.usable
    }
    ledger = Ledger(settings.total_budget_usd, settings.state_path)
    router = Router(
        routing,
        providers,
        ledger,
        Limiter(),
        call_timeout_s=settings.call_timeout_s,
    )
    return Service(
        settings,
        routing,
        router,
        ledger,
        Prompts.load(settings.prompts_path),
        load_embedder(settings.embed_model, settings.embed_cache_path),
    )
