"""Versioned prompt templates. Rendering is a single-pass placeholder substitution over the TEMPLATE only,
so text inside questions/abstracts can never be interpreted as placeholders (prompt-injection-safe formatting)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from ..hashing import sha256_file, sha256_obj

TEMPLATE_DIR = Path(__file__).parent / "templates"
_PH = re.compile(r"\{\{(\w+)\}\}")
TEMPLATE_FILES = {"medqa": "medqa_mcq_v1.json", "pubmedqa": "pubmedqa_ynm_v1.json"}


def _sub(tpl: str, values: dict) -> str:
    def rep(m):
        k = m.group(1)
        if k not in values:
            raise KeyError(f"missing placeholder value: {k}")
        return values[k]

    return _PH.sub(rep, tpl)


@lru_cache(maxsize=None)
def load_template(benchmark: str) -> dict:
    p = TEMPLATE_DIR / TEMPLATE_FILES[benchmark]
    t = json.loads(p.read_text(encoding="utf-8"))
    t["_file"] = p.name
    t["_sha256"] = sha256_file(p)
    return t


@lru_cache(maxsize=None)
def load_profiles() -> dict:
    p = TEMPLATE_DIR / "profiles_v2.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["_sha256"] = sha256_file(p)
    return d


def render(item: dict, instruction: str) -> list[dict]:
    """Return chat messages for an item. Uses only question/options/context; never gold or conclusion."""
    t = load_template(item["benchmark"])
    if item["benchmark"] == "medqa":
        # Official option order preserved (sorted letter keys == source order A..D). Whitespace-trim only.
        opts = "\n".join(
            _sub(t["option_line"], {"letter": k, "text": v.strip()}) for k, v in item["options"].items()
        )
        values = {"question": item["question"].strip(), "options_block": opts}
    elif item["benchmark"] == "pubmedqa":
        ctx = "\n".join(
            _sub(t["context_line"], {"label": c["label"], "text": c["text"].strip()})
            for c in item["context"]
        )
        values = {"question": item["question"].strip(), "context_block": ctx}
    else:
        raise ValueError(item["benchmark"])
    values["instruction"] = t["instructions"][instruction]
    msgs = []
    if t.get("system"):
        msgs.append({"role": "system", "content": t["system"]})
    msgs.append({"role": "user", "content": _sub(t["user"], values)})
    return msgs


def prompt_fingerprint(messages: list[dict]) -> str:
    return sha256_obj(messages)
