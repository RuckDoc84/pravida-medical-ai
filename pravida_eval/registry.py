"""Versioned model registry (JSON, append-only entries). Scores are only comparable when their
protocol fingerprints match (same frozen manifest content apart from model/backend identity)."""

from __future__ import annotations

import json
from pathlib import Path

from .hashing import sha256_obj

REQUIRED = [
    "model_id",
    "entry_version",
    "upstream_id",
    "revision",
    "parameter_count",
    "active_parameter_count",
    "quantization",
    "artifact_hashes",
    "license",
    "hardware_platform",
    "inference_backend",
]
OPTIONAL = [
    "peak_memory_gb",
    "throughput_tok_s",
    "evaluations",
    "clinical_safety_findings",
    "known_limitations",
    "notes",
]
UNKNOWN = "UNKNOWN"  # explicit placeholder; never guess


def validate_entry(e: dict) -> list[str]:
    errs = [f"missing {k}" for k in REQUIRED if k not in e]
    if "artifact_hashes" in e and not isinstance(e["artifact_hashes"], dict):
        errs.append("artifact_hashes must be {relative_path: sha256}")
    for ev in e.get("evaluations", []):
        for k in ("protocol_fingerprint", "manifest_sha256", "benchmark", "profile", "accuracy", "ci95"):
            if k not in ev:
                errs.append(f"evaluation missing {k}")
    return errs


def protocol_fingerprint(manifest: dict) -> str:
    keep = {
        k: manifest[k]
        for k in (
            "benchmark",
            "variant",
            "split",
            "cohort",
            "items_file_sha256",
            "answers_file_sha256",
            "template",
            "profiles",
            "decoding",
            "parser",
            "stats_plan",
            "option_order",
        )
    }
    return sha256_obj(keep)


def comparable(ev_a: dict, ev_b: dict) -> bool:
    return (
        ev_a["protocol_fingerprint"] == ev_b["protocol_fingerprint"] and ev_a["profile"] == ev_b["profile"]
    )


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {"registry_schema": "1.0", "entries": []}
        )

    def latest(self, model_id: str) -> dict | None:
        es = [e for e in self.data["entries"] if e["model_id"] == model_id]
        return max(es, key=lambda e: e["entry_version"]) if es else None

    def add(self, entry: dict) -> dict:
        errs = validate_entry(entry)
        if errs:
            raise ValueError("; ".join(errs))
        prev = self.latest(entry["model_id"])
        if prev and entry["entry_version"] <= prev["entry_version"]:
            raise ValueError("entry_version must increase (append-only)")
        entry = dict(entry, entry_sha256=sha256_obj(entry))
        self.data["entries"].append(entry)
        return entry

    def save(self):
        from .io import write_json

        write_json(self.path, self.data)
