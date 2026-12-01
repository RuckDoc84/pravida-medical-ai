"""Deterministic mock backend for CI and synthetic validation. Never sees gold labels.

Output label and format are pure functions of sha256(prompt). Formats cycle through
strict / markdown / verbose / bare / truncated / empty / think-tag, so parsers and
truncation/missing-data policies are exercised. `fail_first_n` injects transport errors
per prompt to test retry handling.
"""

from __future__ import annotations

import hashlib

from .base import Backend, GenRequest, GenResponse, TransportError

FORMATS = [
    "strict",
    "markdown",
    "verbose",
    "bare",
    "strict",
    "truncated",
    "empty",
    "think",
    "strict",
    "ambiguous",
]


class MockBackend(Backend):
    name = "mock"

    def __init__(self, fail_first_n: int = 0, latency_s: float = 0.0, model: str = "mock-0"):
        self.fail_first_n = fail_first_n
        self.latency_s = latency_s
        self.model = model
        self._attempts: dict[str, int] = {}

    def describe(self):
        return {"backend": self.name, "model": self.model, "fail_first_n": self.fail_first_n}

    def generate(self, req: GenRequest) -> GenResponse:
        text = req.messages[-1]["content"]
        h = hashlib.sha256(text.encode()).digest()
        key = h.hex()
        n = self._attempts.get(key, 0)
        self._attempts[key] = n + 1
        if n < self.fail_first_n:
            raise TransportError("mock transport failure")
        labels = ["A", "B", "C", "D"] if "Options:" in text else ["yes", "no", "maybe"]
        lab = labels[h[0] % len(labels)]
        other = labels[(h[0] + 1) % len(labels)]
        fmt = FORMATS[h[1] % len(FORMATS)]
        finish = "stop"
        content = {
            "strict": f"ANSWER: {lab}",
            "markdown": f"**ANSWER: {lab}**",
            "verbose": f"Considering the findings, the answer is {lab}.",
            "bare": lab,
            "truncated": "Considering the findings, the most likely",
            "empty": "",
            "think": f"<think>maybe {other}</think>\nANSWER: {lab}",
            "ambiguous": f"Answer: {lab}. On reflection, final answer: {other}",
        }[fmt]
        if fmt == "truncated":
            finish = "length"
        return GenResponse(
            content=content,
            reasoning_content=None,
            finish_reason=finish,
            prompt_tokens=len(text.split()),
            completion_tokens=len(content.split()),
            reasoning_tokens=None,
            latency_s=self.latency_s,
            raw_meta={"mock_format": fmt},
        )
