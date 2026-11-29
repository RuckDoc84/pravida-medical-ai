"""Disposable real Uvicorn subprocess for tests; never uses the production backend."""

import argparse
import asyncio
from pathlib import Path

import httpx
import uvicorn
from starlette.responses import JSONResponse
from test_gateway import MOCK_MODEL, response

from benchmark_gateway_v02 import Config, create_app
from gateway_security import Store


class LocalMockTransport(httpx.AsyncBaseTransport):
    def __init__(self, backend):
        self.backend = backend
        self.inner = httpx.AsyncHTTPTransport(trust_env=False)

    async def handle_async_request(self, request):
        request.url = request.url.copy_with(port=self.backend)
        return await self.inner.handle_async_request(request)

    async def aclose(self):
        await self.inner.aclose()


async def backend(scope, receive, send):
    if scope["path"] == "/health":
        await JSONResponse({"status": "ok"})(scope, receive, send)
        return
    from starlette.requests import Request

    body = await Request(scope, receive).json()
    if body["messages"][0]["content"] == "wait":
        await asyncio.sleep(60)
    await JSONResponse(response())(scope, receive, send)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int)
    p.add_argument("--db", type=Path)
    p.add_argument("--backend", type=int)
    a = p.parse_args()
    if a.db:
        app = create_app(
            Config(MOCK_MODEL, body_deadline=0.15, min_interval=0),
            Store(a.db),
            lambda messages, thinking: 9,
            LocalMockTransport(a.backend),
        )
    else:
        app = backend
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=a.port,
        http="h11",
        ws="none",
        proxy_headers=False,
        access_log=False,
        log_level="critical",
        lifespan="on" if a.db else "off",
        timeout_graceful_shutdown=1,
    )
