from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class ResourceBudget:
    """Hard limits for one invocation. Exceeding any -> graceful stop after the current item (logged as deviation)."""

    max_requests: int | None = None
    max_wall_s: float | None = None
    max_completion_tokens_total: int | None = None
    _t0: float = field(default_factory=time.monotonic)
    requests: int = 0
    completion_tokens: int = 0

    def charge(self, completion_tokens: int | None):
        self.requests += 1
        self.completion_tokens += completion_tokens or 0

    def exceeded(self) -> str | None:
        if self.max_requests is not None and self.requests >= self.max_requests:
            return "max_requests"
        if self.max_wall_s is not None and time.monotonic() - self._t0 >= self.max_wall_s:
            return "max_wall_s"
        if (
            self.max_completion_tokens_total is not None
            and self.completion_tokens >= self.max_completion_tokens_total
        ):
            return "max_completion_tokens_total"
        return None


def estimate(
    latency_samples_s: list[float], n_items: int, n_profiles: int, safety_factor: float = 1.25
) -> dict:
    """Projected sequential wall time from MEASURED pilot latencies (median and p90 based)."""
    if not latency_samples_s:
        raise ValueError("no measured latencies")
    s = sorted(latency_samples_s)
    med = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    n = n_items * n_profiles
    return {
        "requests": n,
        "median_latency_s": med,
        "p90_latency_s": p90,
        "projected_hours_median": n * med * safety_factor / 3600,
        "projected_hours_p90": n * p90 * safety_factor / 3600,
        "safety_factor": safety_factor,
        "basis_samples": len(s),
    }
