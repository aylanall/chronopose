"""Opt-in operator authentication and bounded MJPEG connections.

Health and metrics are deliberately exempt for internal monitoring; deploy behind
TLS and network ACLs. This is not a public-facing identity service.
"""
from __future__ import annotations

import base64
import binascii
import hmac
import os
import threading
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

PROBES = {"/api/health", "/health/live", "/health/ready", "/metrics"}


class OperatorBoundary:
    def __init__(self, app, password=None, max_streams=8, origins=()):
        self.app = app
        self.password = password.encode("utf-8") if password else None
        self.max_streams = max_streams
        self.origins = frozenset(origins)
        self._lock = threading.Lock()
        self._streams = 0

    def authorized(self, headers):
        raw = headers.get(b"authorization", b"")
        if len(raw) > 4096:
            return False
        scheme, _, value = raw.partition(b" ")
        if scheme.lower() != b"basic":
            return False
        try:
            user, sep, password = base64.b64decode(value, validate=True).partition(b":")
        except (ValueError, binascii.Error):
            return False
        return bool(sep and hmac.compare_digest(user, b"operator") and
                    hmac.compare_digest(password, self.password))

    def origin_ok(self, scope, headers):
        origin = headers.get(b"origin")
        if origin is None:
            return True  # non-browser clients still require credentials
        try:
            origin = origin.decode("ascii")
            if self.origins:
                return origin in self.origins
            parsed = urlsplit(origin)
            expected_scheme = "https" if scope.get("scheme") == "wss" else "http"
            return (parsed.scheme == expected_scheme and parsed.netloc == headers.get(b"host", b"").decode("ascii")
                    and not parsed.path and not parsed.query and not parsed.fragment)
        except (ValueError, UnicodeError):
            return False

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        headers = dict(scope.get("headers", ()))
        if self.password is not None and (kind == "websocket" or path not in PROBES):
            if not self.authorized(headers) or (kind == "websocket" and not self.origin_ok(scope, headers)):
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await JSONResponse({"detail": "Authentication required"}, status_code=401,
                                       headers={"WWW-Authenticate": 'Basic realm="Chronopose"',
                                                "Cache-Control": "no-store"})(scope, receive, send)
                return
        streaming = kind == "http" and path.startswith("/api/cameras/") and path.endswith("/stream")
        if streaming:
            with self._lock:
                available = self._streams < self.max_streams
                if available:
                    self._streams += 1
            if not available:
                await JSONResponse({"detail": "Stream capacity reached"}, status_code=503,
                                   headers={"Retry-After": "5"})(scope, receive, send)
                return

        async def secured_send(message):
            if message["type"] == "http.response.start":
                existing = [(k, v) for k, v in message.get("headers", []) if k.lower() not in
                            {b"cache-control", b"x-content-type-options", b"x-frame-options", b"referrer-policy"}]
                message = {**message, "headers": existing + [
                    (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"), (b"referrer-policy", b"no-referrer")]}
            await send(message)

        try:
            await self.app(scope, receive, secured_send)
        finally:
            if streaming:
                with self._lock:
                    self._streams -= 1


def settings():
    password = os.environ.get("CHRONOPOSE_OPERATOR_PASSWORD")
    if password is not None and len(password) < 16:
        raise ValueError("CHRONOPOSE_OPERATOR_PASSWORD must contain at least 16 characters")
    max_streams = int(os.environ.get("CHRONOPOSE_MAX_STREAMS", "8"))
    if not 1 <= max_streams <= 64:
        raise ValueError("CHRONOPOSE_MAX_STREAMS must be within 1..64")
    origins = tuple(s.strip() for s in os.environ.get("CHRONOPOSE_ALLOWED_ORIGINS", "").split(",") if s.strip())
    return {"password": password, "max_streams": max_streams, "origins": origins}
