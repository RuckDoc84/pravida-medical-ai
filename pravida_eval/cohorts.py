"""Deterministic cohort selection: proportional stratified sampling (largest-remainder allocation,
ties broken by stratum name), within-stratum order = sha256(seed, id). No RNG state, so the result is
identical across Python versions and platforms. Output IDs are returned in official (source) order."""

from __future__ import annotations

from collections import defaultdict

from .hashing import rank_key, sha256_id_list


def allocate(strata_sizes: dict[str, int], n: int) -> dict[str, int]:
    total = sum(strata_sizes.values())
    if n > total:
        raise ValueError("n exceeds population")
    quotas = {s: n * c / total for s, c in strata_sizes.items()}
    alloc = {s: int(q) for s, q in quotas.items()}
    rem = n - sum(alloc.values())
    order = sorted(strata_sizes, key=lambda s: (-(quotas[s] - alloc[s]), s))
    for s in order[:rem]:
        alloc[s] += 1
    return alloc


def select(
    ids_with_strata: list[tuple[str, str]], n: int, seed: str, exclude: set[str] = frozenset()
) -> dict:
    pool = [(i, s) for i, s in ids_with_strata if i not in exclude]
    by = defaultdict(list)
    for i, s in pool:
        by[s].append(i)
    alloc = allocate({s: len(v) for s, v in by.items()}, n)
    chosen = set()
    for s, v in by.items():
        chosen.update(sorted(v, key=lambda i: rank_key(seed, i))[: alloc[s]])
    order = [i for i, _ in pool if i in chosen]
    return {
        "seed": seed,
        "n": n,
        "allocation": dict(sorted(alloc.items())),
        "ids": order,
        "ids_sha256": sha256_id_list(order),
        "pool_size": len(pool),
    }
