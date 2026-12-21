"""Pure ASGI middleware that stamps the request entry time.

Pure ASGI (not BaseHTTPMiddleware) so it adds no buffering to streaming responses and
almost no overhead. Auth and body parsing then count toward measured gateway overhead.
"""

import time

from starlette.types import ASGIApp, Receive, Scope, Send


class TimingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            scope.setdefault("state", {})["t_start"] = time.perf_counter()
        await self.app(scope, receive, send)
