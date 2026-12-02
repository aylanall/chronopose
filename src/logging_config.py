"""JSON logs on stdout; no request payloads, raw URLs or exception messages."""
import json
import logging
import re
from datetime import datetime, timezone

from opentelemetry import trace

URL = re.compile(r"[a-z][a-z0-9+.-]*://[^\s]+", re.I)
SECRET = re.compile(r"(?i)(password|passwd|token|secret|authorization)(\s*[:=]\s*)[^\s,;]+")
EVENT = re.compile(r"event_id=([a-zA-Z0-9_-]{1,64})")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        message = SECRET.sub(r"\1\2[redacted]", URL.sub("[url]", record.getMessage()))
        result = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname, "logger": record.name,
            "message": message,
        }
        event = EVENT.search(message)
        if event:
            result["event_id"] = event.group(1)
        context = trace.get_current_span().get_span_context()
        if context.is_valid:
            result.update(trace_id=f"{context.trace_id:032x}", span_id=f"{context.span_id:016x}")
        if record.exc_info and record.exc_info[0]:
            result["exception_type"] = record.exc_info[0].__name__
        return json.dumps(result, ensure_ascii=False)


def configure_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
