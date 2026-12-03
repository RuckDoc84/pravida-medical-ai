"""Deterministic statistics (stdlib only). Bootstrap uses random.Random(seed).random(), whose output
sequence Python documents as reproducible across versions (unlike randrange/choice)."""

from __future__ import annotations

import math
import random

Z95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _percentile(sorted_vals, q):
    # linear interpolation (type 7)
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _resample_idx(rng, n):
    return [int(rng.random() * n) for _ in range(n)]


def bootstrap_ci(
    values: list[float], B: int = 10000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(sum(values[i] for i in _resample_idx(rng, n)) / n for _ in range(B))
    return (_percentile(stats, alpha / 2), _percentile(stats, 1 - alpha / 2))


def paired_bootstrap_diff(
    a: list[int], b: list[int], B: int = 10000, seed: int = 0, alpha: float = 0.05
) -> dict:
    if len(a) != len(b):
        raise ValueError("paired vectors differ in length")
    rng = random.Random(seed)
    n = len(a)
    d = [x - y for x, y in zip(a, b, strict=True)]
    stats = sorted(sum(d[i] for i in _resample_idx(rng, n)) / n for _ in range(B))
    return {
        "diff": sum(d) / n,
        "ci": (_percentile(stats, alpha / 2), _percentile(stats, 1 - alpha / 2)),
        "B": B,
        "seed": seed,
    }


def mcnemar_exact(a: list[int], b: list[int]) -> dict:
    """Exact two-sided McNemar (binomial on discordant pairs, p=0.5)."""
    b01 = sum(1 for x, y in zip(a, b, strict=True) if x == 1 and y == 0)
    b10 = sum(1 for x, y in zip(a, b, strict=True) if x == 0 and y == 1)
    n = b01 + b10
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"a_only": b01, "b_only": b10, "p": p}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(order)
    out, running, still = {}, 0.0, True
    for i, k in enumerate(order):
        adj = min(1.0, max(running, (m - i) * pvals[k]))
        running = adj
        reject = still and pvals[k] <= alpha / (m - i)
        still = still and reject
        out[k] = {"p": pvals[k], "p_holm": adj, "reject": reject}
    return out


def confusion(gold: list[str], pred: list[str | None], labels: list[str]) -> dict:
    """Rows = gold, columns = predicted labels + '__none__' (unparsed/missing/truncated)."""
    cols = labels + ["__none__"]
    m = {g: {c: 0 for c in cols} for g in labels}
    for g, p in zip(gold, pred, strict=True):
        m[g][p if p in labels else "__none__"] += 1
    return m


def class_metrics(gold, pred, labels) -> dict:
    cm = confusion(gold, pred, labels)
    per = {}
    for c in labels:
        tp = cm[c][c]
        fn = sum(cm[c].values()) - tp
        fp = sum(cm[g][c] for g in labels if g != c)
        sens = tp / (tp + fn) if tp + fn else float("nan")
        prec = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) and not math.isnan(sens) else 0.0
        per[c] = {"support": tp + fn, "sensitivity": sens, "precision": prec, "f1": f1}
    valid = [c for c in labels if per[c]["support"] > 0]
    return {
        "confusion": cm,
        "per_class": per,
        "macro_f1": sum(per[c]["f1"] for c in valid) / len(valid) if valid else float("nan"),
        "balanced_accuracy": sum(per[c]["sensitivity"] for c in valid) / len(valid)
        if valid
        else float("nan"),
    }
