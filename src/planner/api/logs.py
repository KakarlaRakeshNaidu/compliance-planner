"""One JSON object per log line, each carrying the id of the request it belongs to.

Log calls pass extra fields as `extra={"fields": {...}}`. Callers log counts,
costs, model ids and error types only: never a scenario, document text or key.
"""

from __future__ import annotations

import json
import logging
import time
from contextvars import ContextVar
from typing import Any

# "-" outside a request, e.g. during startup.
request_id: ContextVar[str] = ContextVar("request_id", default="-")


def stamp_request_ids() -> None:
    """Record the request id when a line is logged, not when it is written out,
    so a handler that formats later still shows the right request."""
    make = logging.getLogRecordFactory()
    if getattr(make, "stamps_request_id", False):
        return

    def stamped(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = make(*args, **kwargs)
        record.request_id = request_id.get()
        return record

    stamped.stamps_request_id = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(stamped)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": time.strftime(
                "%Y-%m-%dT%H:%M:%S%z", time.localtime(record.created)
            ),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            line.update(fields)
        if record.exc_info and record.exc_info[0] is not None:
            line["error_class"] = record.exc_info[0].__name__
            line["traceback"] = self.formatException(record.exc_info)
        return json.dumps(line, default=str)


def configure(level: str) -> None:
    stamp_request_ids()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # Request lines come from our own middleware, with the request id.
    logging.getLogger("uvicorn.access").disabled = True
    # The HTTP client logs every provider URL at INFO; that adds nothing here.
    logging.getLogger("httpx").setLevel(logging.WARNING)
