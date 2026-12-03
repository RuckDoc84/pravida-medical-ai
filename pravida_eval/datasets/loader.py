from __future__ import annotations

import os
from pathlib import Path

from ..io import read_jsonl

BENCHMARKS = {
    "medqa": {
        "variant": "medqa_us_4opt",
        "labels": ["A", "B", "C", "D"],
        "test_split": "test",
        "dev_split": "dev",
    },
    "pubmedqa": {
        "variant": "pubmedqa_pqal",
        "labels": ["yes", "no", "maybe"],
        "test_split": "test",
        "dev_split": "cv_pool",
    },
}

FORBIDDEN_ITEM_KEYS = {
    "answer",
    "answer_idx",
    "answer_text",
    "final_decision",
    "long_answer",
    "LONG_ANSWER",
    "reasoning_required_pred",
    "reasoning_free_pred",
}


def benchmark_dir(explicit: str | None = None) -> Path:
    """Benchmark directory is configuration, never hard-coded (Mac Studio path is owner-supplied)."""
    d = explicit or os.environ.get("PRAVIDA_BENCHMARK_DIR")
    if not d:
        raise RuntimeError("Set --benchmark-dir or PRAVIDA_BENCHMARK_DIR")
    return Path(d)


def load_items(bdir: Path, variant: str, split: str) -> list[dict]:
    rows = list(read_jsonl(Path(bdir) / "normalized" / f"{variant}.{split}.items.jsonl"))
    for r in rows:
        leaked = FORBIDDEN_ITEM_KEYS & set(r)
        if leaked:
            raise ValueError(f"gold/conclusion field(s) {leaked} present in items file for {r.get('id')}")
    return rows


def load_answers(bdir: Path, variant: str, split: str) -> dict[str, str]:
    return {
        r["id"]: r["answer"]
        for r in read_jsonl(Path(bdir) / "normalized" / f"{variant}.{split}.answers.jsonl")
    }
