"""Find the JSON object in a model's reply.

Models wrap JSON in code fences, put a sentence before it, or think out loud in
<think> tags first. The first text that parses as a JSON object wins.
"""

from __future__ import annotations

import json
import re
from typing import Any

_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class JsonNotFound(ValueError):
    """The reply holds no JSON object."""


def extract_json(text: str) -> dict[str, Any]:
    text = _THINKING.sub("", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise JsonNotFound("the reply holds no JSON object")
