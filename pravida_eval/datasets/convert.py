"""Deterministic conversion of verified raw benchmark files to the normalized schema.

Pure standard library. Never executes code shipped with datasets; only parses JSON/JSONL.
Inputs are treated as untrusted data.

Normalized item schema (items file):
  id            stable string id
  benchmark     "medqa" | "pubmedqa"
  variant       "medqa_us_4opt" | "medqa_us_5opt" | "pubmedqa_pqal"
  split         medqa: train/dev/test ; pubmedqa: test (official 500) / cv_pool (other 500 of PQA-L)
  question      verbatim question text
  options       ordered dict letter->text (MedQA, official order) or {"yes","no","maybe"} labels (PubMedQA)
  context       null (MedQA) or list of {"label","text"} abstract sections (PubMedQA, conclusion EXCLUDED)
  source        {"dataset","file","line_index"|"pmid"}
  meta          non-prompt metadata (medqa meta_info; pubmedqa year, mesh)
  content_sha256 hash of canonical (question, options, context)
Answers file: {"id","answer"} (+ "answer_text" for MedQA).
"""

from __future__ import annotations

import json
from pathlib import Path

from ..hashing import sha256_obj
from ..io import write_jsonl

CONVERTER_VERSION = "1.0.0"
PUBMEDQA_LABELS = ["yes", "no", "maybe"]
MEDQA_SPLITS = {"train": "train", "dev": "dev", "test": "test"}


def _content_hash(question, options, context):
    return sha256_obj({"question": question, "options": options, "context": context})


def convert_medqa(us_dir: Path, out_dir: Path) -> dict:
    """us_dir = <jind11 zip>/data_clean/questions/US"""
    stats = {}
    for variant, prefix, fname in [
        ("medqa_us_4opt", "medqa-us4", "4_options/phrases_no_exclude_{split}.jsonl"),
        ("medqa_us_5opt", "medqa-us5", "{split}.jsonl"),
    ]:
        for split in MEDQA_SPLITS:
            rel = fname.format(split=split)
            items, answers = [], []
            with open(us_dir / rel, encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    r = json.loads(line)
                    options = {k: r["options"][k] for k in sorted(r["options"])}
                    if r["answer_idx"] not in options:
                        raise ValueError(f"{rel}:{idx} answer_idx not in options")
                    iid = f"{prefix}-{split}-{idx:05d}"
                    items.append(
                        {
                            "id": iid,
                            "benchmark": "medqa",
                            "variant": variant,
                            "split": split,
                            "question": r["question"],
                            "options": options,
                            "context": None,
                            "source": {
                                "dataset": "jind11/MedQA (Google Drive data_clean.zip)",
                                "file": f"data_clean/questions/US/{rel}",
                                "line_index": idx,
                            },
                            "meta": {"meta_info": r.get("meta_info")},
                            "content_sha256": _content_hash(r["question"], options, None),
                        }
                    )
                    answers.append({"id": iid, "answer": r["answer_idx"], "answer_text": r["answer"]})
            write_jsonl(out_dir / f"{variant}.{split}.items.jsonl", items)
            write_jsonl(out_dir / f"{variant}.{split}.answers.jsonl", answers)
            stats[f"{variant}.{split}"] = len(items)
    return stats


def convert_pubmedqa(gh_data_dir: Path, out_dir: Path) -> dict:
    """gh_data_dir = pubmedqa GitHub repo data/ (ori_pqal.json, test_ground_truth.json)"""
    ori = json.loads((gh_data_dir / "ori_pqal.json").read_text(encoding="utf-8"))
    gt = json.loads((gh_data_dir / "test_ground_truth.json").read_text(encoding="utf-8"))
    if not set(gt) <= set(ori):
        raise ValueError("official test PMIDs not all present in ori_pqal.json")
    for pmid, lab in gt.items():
        if ori[pmid]["final_decision"] != lab:
            raise ValueError(f"label mismatch for {pmid}")
    stats = {}
    for split in ("test", "cv_pool"):
        pmids = sorted((p for p in ori if (p in gt) == (split == "test")), key=int)
        items, answers = [], []
        for pmid in pmids:
            r = ori[pmid]
            if len(r["CONTEXTS"]) != len(r["LABELS"]):
                raise ValueError(f"context/label length mismatch {pmid}")
            context = [{"label": lab, "text": t} for lab, t in zip(r["LABELS"], r["CONTEXTS"], strict=True)]
            options = {k: k for k in PUBMEDQA_LABELS}
            iid = f"pubmedqa-{pmid}"
            items.append(
                {
                    "id": iid,
                    "benchmark": "pubmedqa",
                    "variant": "pubmedqa_pqal",
                    "split": split,
                    "question": r["QUESTION"],
                    "options": options,
                    "context": context,
                    "source": {"dataset": "pubmedqa/pubmedqa GitHub data/ori_pqal.json", "pmid": pmid},
                    # LONG_ANSWER (the abstract conclusion) and reasoning_*_pred are deliberately excluded.
                    "meta": {"year": r.get("YEAR"), "meshes": r.get("MESHES")},
                    "content_sha256": _content_hash(r["QUESTION"], options, context),
                }
            )
            answers.append({"id": iid, "answer": r["final_decision"]})
        write_jsonl(out_dir / f"pubmedqa_pqal.{split}.items.jsonl", items)
        write_jsonl(out_dir / f"pubmedqa_pqal.{split}.answers.jsonl", answers)
        stats[f"pubmedqa_pqal.{split}"] = len(items)
    return stats
