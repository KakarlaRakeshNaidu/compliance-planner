"""Adapter for the Messages API."""

from __future__ import annotations

import httpx

from planner.core.config import ModelEntry
from planner.llm.base import (
    CallRequest,
    CallResult,
    ProviderError,
    Truncated,
    post_json,
    usage_count,
)

API_VERSION = "2023-06-01"


class MessagesProvider:
    def __init__(
        self, entry: ModelEntry, api_key: str, client: httpx.AsyncClient
    ) -> None:
        self.entry = entry
        self.api_key = api_key
        self.client = client
        # People write the base URL both with and without /v1; accept either.
        base = entry.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self.url = base + "/messages"

    async def complete(self, request: CallRequest) -> CallResult:
        body = {
            **self.entry.params,
            "model": self.entry.model,
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
            "temperature": 0,
            # Unlike Chat Completions, this API refuses a call without max_tokens.
            "max_tokens": request.max_output_tokens,
        }

        data = await post_json(
            self.client,
            self.url,
            headers={"x-api-key": self.api_key, "anthropic-version": API_VERSION},
            body=body,
            timeout_s=request.timeout_s,
            secret=self.api_key,
        )

        if data.get("stop_reason") == "max_tokens":
            raise Truncated(request.max_output_tokens)
        blocks = data.get("content")
        if not isinstance(blocks, list):
            blocks = []
        # Only "text" blocks are the answer; thinking or tool blocks are skipped.
        text = "".join(
            block["text"]
            for block in blocks
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
        if not text.strip():
            raise ProviderError(
                "provider reply has no text", retryable=True, may_have_run=True
            )

        usage = data.get("usage")
        return CallResult(
            text=text,
            model=str(data.get("model") or self.entry.model),
            input_tokens=usage_count(usage, "input_tokens"),
            output_tokens=usage_count(usage, "output_tokens"),
        )
