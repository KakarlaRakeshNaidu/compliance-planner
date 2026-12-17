"""Adapter for any server that speaks the Chat Completions API."""

from __future__ import annotations

import httpx

from planner.core.config import ModelEntry
from planner.llm.base import (
    CallRequest,
    CallResult,
    ProviderError,
    Refused,
    Truncated,
    post_json,
    smaller_output_cap,
    usage_count,
)


OTHER_CAP_FIELD = "max_completion_tokens"


class ChatCompletionsProvider:
    def __init__(
        self, entry: ModelEntry, api_key: str, client: httpx.AsyncClient
    ) -> None:
        self.entry = entry
        self.api_key = api_key
        self.client = client
        # Keep whatever path the provider documents, e.g. /v1beta/openai/.
        self.url = entry.base_url.rstrip("/") + "/chat/completions"

        # Newer models take only max_completion_tokens and many other servers
        # only max_tokens. Nothing in a model entry says which, so the first
        # refusal does, and the adapter remembers.
        self._cap_field = "max_tokens"
        self._largest_output: int | None = None

    async def complete(self, request: CallRequest) -> CallResult:
        # Nothing optional is sent unless the entry's params ask for it: several
        # models refuse a temperature, for example.
        cap = min(
            request.max_output_tokens, self._largest_output or request.max_output_tokens
        )
        for _ in range(3):
            try:
                return await self._send(request, cap)
            except Refused as error:
                if self._cap_field == "max_tokens" and OTHER_CAP_FIELD in str(error):
                    self._cap_field = OTHER_CAP_FIELD
                elif (smaller := smaller_output_cap(error, cap)) is not None:
                    self._largest_output = cap = smaller
                else:
                    raise
        raise ProviderError("provider refused every form of the request")

    async def _send(self, request: CallRequest, cap: int) -> CallResult:
        body = {
            **self.entry.params,
            "model": self.entry.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            self._cap_field: cap,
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
            raise Truncated(cap)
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
