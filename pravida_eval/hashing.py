"""Deterministic hashing helpers. Canonical JSON = sorted keys, no whitespace, UTF-8, ensure_ascii=False."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_obj(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_id_list(ids: Iterable[str]) -> str:
    """Hash of an ordered ID list: newline-joined, trailing newline."""
    return sha256_text("".join(f"{i}\n" for i in ids))


def rank_key(seed: str, item_id: str) -> str:
    """Platform-independent pseudo-random rank for seeded selection (no RNG state involved)."""
    return sha256_text(f"{seed}\x1f{item_id}")
