"""Bounded research-only OpenAI-compatible gateway for the frozen local engine."""

import argparse
import asyncio
import json
import math
import os
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from gateway_security import Denied, Store

UPSTREAM = "http://127.0.0.1:8080/v1/chat/completions"
PROFILES = {
    "lingsante-native": (False, None),
    "lingsante-r256": (True, 256),
    "lingsante-r1024": (True, 1024),
    "lingsante-thinking": (True, None),
}
FIELDS = frozenset(
    [
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "seed",
        "stream",
        "top_p",
        "n",
    ]
)
CHAT = "/v1/chat/completions"
PATH_OR_TRACE = re.compile(
    r"""(?i)(?:traceback\s*\(|</?think>|file://|(?:^|[\s"'`(])[a-z]:[\\/]"""
    r"""|(?:^|[\s"'`(])\\\\|(?<![\w:/])/(?:[\w.~-]+/)+[\w.~-]+)"""
)


@dataclass(frozen=True)
class Config:
    model_path: str
    max_input: int = 16384
    max_completion: int = 4096
    max_context: int = 20480
    max_body: int = 262144
    max_response: int = 1048576
    simultaneous: int = 1
    body_deadline: float = 15
    upstream_deadline: float = 900
    min_interval: float = 0.25

    def __post_init__(self):
        for field, maximum in {
            "max_input": 131072,
            "max_completion": 8192,
            "max_context": 139264,
            "max_body": 1048576,
            "max_response": 4194304,
            "simultaneous": 4,
        }.items():
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"Invalid {field}")
        for field, low, high in [
            ("body_deadline", 0.01, 60),
            ("upstream_deadline", 0.01, 1800),
            ("min_interval", 0, 60),
        ]:
            value = getattr(self, field)
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"Invalid {field}")
        if not self.model_path or not os.path.isabs(self.model_path):
            raise ValueError("Absolute operator-configured upstream model path required")


def error(status, text):
    return JSONResponse(
        {"error": {"message": text, "type": "gateway_error"}},
        status_code=status,
        headers={"Cache-Control": "no-store", "Connection": "close"},
    )


def json_object(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject(_):
        raise ValueError("Nonfinite JSON number")

    result = json.loads(
        data.decode("utf-8", errors="strict"), object_pairs_hook=pairs, parse_constant=reject
    )
    if not isinstance(result, dict):
        raise ValueError("JSON object required")
    seen = 0

    def validate(value, depth):
        nonlocal seen
        seen += 1
        if depth > 12 or seen > 4096:
            raise ValueError("JSON complexity")
        if isinstance(value, dict):
            for key, child in value.items():
                key.encode("utf-8", errors="strict")
                validate(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                validate(child, depth + 1)
        elif isinstance(value, str):
            value.encode("utf-8", errors="strict")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Nonfinite JSON number")

    validate(result, 0)
    return result


async def read_body(req, config):
    if req.headers.getlist("transfer-encoding") or req.headers.getlist("content-encoding"):
        raise Denied(400, "Unsupported body framing or encoding")
    lengths = req.headers.getlist("content-length")
    if len(lengths) != 1 or re.fullmatch(r"[0-9]{1,10}", lengths[0], re.ASCII) is None:
        raise Denied(400, "Exactly one valid Content-Length required")
    expected = int(lengths[0])
    if expected > config.max_body:
        raise Denied(413, "Request too large")
    types = req.headers.getlist("content-type")
    if (
        len(types) != 1
        or re.fullmatch(
            r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?',
            types[0].strip(),
            flags=re.IGNORECASE | re.ASCII,
        )
        is None
    ):
        raise Denied(415, "UTF-8 JSON required")
    buffer = bytearray()
    clock = asyncio.get_running_loop().time
    deadline = clock() + config.body_deadline
    async with asyncio.timeout_at(deadline):
        async for chunk in req.stream():
            if len(buffer) + len(chunk) > expected:
                raise Denied(400, "Request length mismatch")
            buffer.extend(chunk)
    if clock() >= deadline:
        raise TimeoutError("Request body deadline")
    if len(buffer) != expected:
        raise Denied(400, "Request length mismatch")
    return json_object(buffer)


def translate(body, config):
    if body.keys() - FIELDS or not isinstance(body.get("model"), str) or body["model"] not in PROFILES:
        raise ValueError("Unsupported request fields or model")
    alias = body["model"]
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 64:
        raise ValueError("Invalid messages")
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.keys() != {"role", "content"}
            or message["role"] not in ("system", "assistant", "user")
            or not isinstance(message["content"], str)
            or not message["content"].strip()
        ):
            raise ValueError("Invalid text message")
    if messages[-1]["role"] != "user" or body.get("stream", False) is not False:
        raise ValueError("Unsupported role or streaming")
    for name, expected, supported in (
        ("n", 1, (int,)),
        ("seed", 42, (int,)),
        ("temperature", 0, (int, float)),
        ("top_p", 1, (int, float)),
    ):
        value = body.get(name, expected)
        if type(value) not in supported or value != expected:
            raise ValueError("Unsupported sampling")
    if {"max_tokens", "max_completion_tokens"} <= body.keys():
        raise ValueError("Conflicting token limits")
    cap = body.get("max_completion_tokens", body.get("max_tokens", config.max_completion))
    thinking, budget = PROFILES[alias]
    if (
        type(cap) is not int
        or not 1 <= cap <= config.max_completion
        or (budget is not None and cap < budget + 33)
    ):
        raise ValueError("Invalid completion allocation")
    payload = {
        "model": config.model_path,
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": cap,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if budget is not None:
        payload["reasoning_budget"] = budget
    return alias, payload, thinking


async def fetch(payload, config, transport):
    body = bytearray()
    clock = asyncio.get_running_loop().time
    deadline = clock() + config.upstream_deadline
    async with asyncio.timeout_at(deadline):
        async with httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(config.upstream_deadline, connect=min(5, config.upstream_deadline)),
        ) as client:
            async with client.stream(
                "POST",
                UPSTREAM,
                json=payload,
                headers={"Accept-Encoding": "identity", "Connection": "close"},
            ) as resp:
                media = resp.headers.get("content-type", "").partition(";")[0].strip().lower()
                if (
                    resp.status_code != 200
                    or media != "application/json"
                    or resp.headers.get("content-encoding", "identity").lower() != "identity"
                ):
                    raise ValueError("Unexpected upstream result")
                if resp.is_stream_consumed:  # httpx MockTransport may eagerly buffer test responses
                    body.extend(resp.content[: config.max_response + 1])
                else:
                    async for chunk in resp.aiter_raw():
                        if len(body) + len(chunk) > config.max_response:
                            raise ValueError("Upstream response limit")
                        body.extend(chunk)
    if clock() >= deadline:
        raise TimeoutError("Upstream response deadline")
    if len(body) > config.max_response:
        raise ValueError("Upstream response limit")
    return json_object(body)


def reconcile(raw, alias, rid, prompt, cap, model_path):
    if raw.get("model") != model_path:
        raise ValueError("Unexpected upstream model identity")
    choices = raw["choices"]
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Unexpected choices")
    choice = choices[0]
    if (
        type(choice["index"]) is not int
        or choice["index"] != 0
        or choice["finish_reason"] not in ("stop", "length")
    ):
        raise ValueError("Unexpected choice")
    message = choice["message"]
    content = message["content"]
    if (
        message["role"] != "assistant"
        or (content is not None and not isinstance(content, str))
        or (content is None and choice["finish_reason"] != "length")
        or (content and (model_path in content or PATH_OR_TRACE.search(content)))
        or message.get("tool_calls")
        or message.get("function_call")
    ):
        raise ValueError("Unexpected assistant content")
    usage = raw["usage"]
    inputs, actual, total = (usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if (
        any(type(i) is not int for i in (inputs, actual, total, cached))
        or inputs != prompt
        or not 0 <= actual <= cap
        or total != inputs + actual
        or cached != 0
    ):
        raise ValueError("Unexpected upstream accounting")
    return {
        "id": "chatcmpl-" + rid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": alias,
        "choices": [
            {
                "index": 0,
                "finish_reason": choice["finish_reason"],
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": inputs, "completion_tokens": actual, "total_tokens": total},
    }, actual


def create_app(config, store, count, transport=None):
    failed = False
    last = float("-inf")

    @asynccontextmanager
    async def lifespan(_):
        with store.operator_lock():
            store.recover_on_startup()
            yield

    def authenticate(req):
        if failed:
            raise Denied(503, "Gateway requires operator review")
        supplied = req.headers.getlist("authorization")
        if len(supplied) > 1:
            raise Denied(400, "Duplicate authorization header")
        if not supplied or not supplied[0].startswith("Bearer "):
            raise Denied(401, "Unauthorized")
        bearer = supplied[0][7:]
        store.authenticate(bearer)
        return bearer

    def finish(rid, actual):
        nonlocal failed
        try:
            store.finish(rid, actual)
        except (OSError, sqlite3.Error):
            failed = True
            raise

    async def health(req):
        authenticate(req)
        pending = store.status()
        return JSONResponse(
            {
                "status": "review_required" if any(x["state"] == "uncertain" for x in pending) else "ok",
                "gateway_version": "0.2",
                "busy": any(x["state"] == "active" for x in pending),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def models(req):
        authenticate(req)
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"id": alias, "object": "model", "owned_by": "pravida", "created": 0}
                    for alias in PROFILES
                ],
            },
            headers={"Cache-Control": "no-store"},
        )

    async def complete(req):
        nonlocal last
        bearer = authenticate(req)
        try:
            alias, payload, thinking = translate(await read_body(req, config), config)
        except TimeoutError as exc:
            raise Denied(408, "Request body deadline") from exc
        except ClientDisconnect as exc:
            raise Denied(400, "Request interrupted") from exc
        except (ValueError, TypeError, RecursionError, OverflowError) as exc:
            raise Denied(400, "Invalid request") from exc
        try:
            prompt = count(payload["messages"], thinking)
            if type(prompt) is not int or prompt < 1:
                raise ValueError("Invalid token count")
        except Exception as exc:
            raise Denied(503, "Tokenizer unavailable") from exc
        cap = payload["max_tokens"]
        if prompt > config.max_input or prompt + cap > config.max_context:
            raise Denied(413, "Context allocation exceeded")
        now = time.monotonic()
        if now - last < config.min_interval:
            raise Denied(429, "Request rate exceeded")
        # A request that began reading before a database fault may have resumed after it.
        if failed:
            raise Denied(503, "Gateway requires operator review")
        rid = store.reserve(bearer, alias, prompt, cap, config.simultaneous)
        last = now
        try:
            raw = await fetch(payload, config, transport)
            result, actual = reconcile(raw, alias, rid, prompt, cap, config.model_path)
        except asyncio.CancelledError:
            finish(rid, None)
            raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            finish(rid, None)
            raise Denied(504, "Inference backend deadline") from exc
        except Exception as exc:
            finish(rid, None)
            raise Denied(502, "Inference backend failure") from exc
        finish(rid, actual)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    async def handle(exc_request: Request, exc: Denied):
        return error(exc.status, exc.message)

    async def database_failure(exc_request: Request, exc: Exception):
        nonlocal failed
        failed = True
        return error(503, "Gateway state unavailable")

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", models, methods=["GET"]),
            Route(CHAT, complete, methods=["POST"]),
        ],
        lifespan=lifespan,
        exception_handlers={Denied: handle, sqlite3.Error: database_failure, OSError: database_failure},
    )
    app.router.redirect_slashes = False
    return app


def main():
    import uvicorn

    from gateway_tokenizer import CpuTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8081, choices=range(1024, 65536), metavar="1024..65535")
    for name, kind, default in [
        ("max-input", int, 16384),
        ("max-completion", int, 4096),
        ("max-context", int, 20480),
        ("max-body", int, 262144),
        ("max-response", int, 1048576),
        ("simultaneous", int, 1),
        ("body-deadline", float, 15),
        ("upstream-deadline", float, 900),
        ("min-interval", float, 0.25),
    ]:
        parser.add_argument("--" + name, type=kind, default=default)
    args = vars(parser.parse_args())
    args["model_path"] = str(args["model_path"].resolve(strict=True))
    store, port = Store(args.pop("db")), args.pop("port")
    config = Config(**args)
    os.umask(0o077)
    uvicorn.run(
        create_app(config, store, CpuTokenizer(Path(config.model_path))),
        host="127.0.0.1",
        port=port,
        workers=1,
        access_log=False,
        proxy_headers=False,
        http="h11",
        ws="none",
        server_header=False,
        limit_concurrency=16,
        timeout_keep_alive=3,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
