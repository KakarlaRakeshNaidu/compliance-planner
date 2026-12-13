"""Adapter for any server that speaks the Chat Completions API."""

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


class ChatCompletionsProvider:
    def __init__(
        self, entry: ModelEntry, api_key: str, client: httpx.AsyncClient
    ) -> None:
        self.entry = entry
        self.api_key = api_key
        self.client = client
        # Keep whatever path the provider documents, e.g. /v1beta/openai/.
        self.url = entry.base_url.rstrip("/") + "/chat/completions"

    async def complete(self, request: CallRequest) -> CallResult:
        body = {
            **self.entry.params,
            "model": self.entry.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": 0,
            "max_tokens": request.max_output_tokens,
        }
        # Many compatible servers reject response_format, so it is opt-in per model.
        if self.entry.json_mode:
            body["response_format"] = {"type": "json_object"}

        data = await post_json(
            self.client,
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            body=body,
            timeout_s=request.timeout_s,
            secret=self.api_key,
        )

        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, dict):
            choice = {}
        if choice.get("finish_reason") == "length":
            raise Truncated(request.max_output_tokens)
        message = choice.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ProviderError(
                "provider reply has no text", retryable=True, may_have_run=True
            )

        usage = data.get("usage")
        return CallResult(
            text=text,
            model=str(data.get("model") or self.entry.model),
            input_tokens=usage_count(usage, "prompt_tokens"),
            output_tokens=usage_count(usage, "completion_tokens"),
        )
