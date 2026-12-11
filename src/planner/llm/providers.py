"""Pick the adapter for a model entry's `api` field."""

from __future__ import annotations

import httpx

from planner.core.config import ModelEntry
from planner.llm.anthropic_provider import MessagesProvider
from planner.llm.base import Provider
from planner.llm.openai_provider import ChatCompletionsProvider


def provider_for(
    entry: ModelEntry, api_key: str, client: httpx.AsyncClient
) -> Provider:
    if entry.api == "anthropic":
        return MessagesProvider(entry, api_key, client)
    return ChatCompletionsProvider(entry, api_key, client)
