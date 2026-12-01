from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class TransportError(Exception):
    """Retryable: connection failure, timeout, HTTP 429/5xx. Never raised for a well-formed model reply."""


class FatalBackendError(Exception):
    """Stop the run cleanly (auth/config error, quota exhausted, operator-review latch, upstream deadline)."""


class NonRetryableFailure(Exception):
    """Record this item as missing (with reason) and continue; retrying would repeat a deterministic rejection."""


class EndpointNotAllowed(Exception):
    """Raised before any network I/O if the endpoint is not explicitly allow-listed or is deny-listed."""


@dataclass
class GenRequest:
    messages: list[dict]
    max_completion_tokens: int
    thinking: str  # "off" | "on" | "controlled"
    reasoning_controller: dict | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = 42
    alias: str | None = None  # gateway profile alias (benchmark_gateway_v02.py:24-29)


@dataclass
class GenResponse:
    content: str | None
    reasoning_content: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    latency_s: float
    raw_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class Backend:
    name = "base"

    def describe(self) -> dict:
        """Static description captured into the run manifest."""
        return {"backend": self.name}

    def generate(self, req: GenRequest) -> GenResponse:  # pragma: no cover
        raise NotImplementedError
