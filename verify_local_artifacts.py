"""Read-only local evidence. Do not print source prompts or model contents."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(value, label):
    if not value:
        raise RuntimeError(label)


def checks(base, table):
    for name, digest in table.items():
        require(sha(base / name) == digest, "Digest mismatch: " + name)
    return len(table)


def run(tools, zoo):
    m = zoo / "models/medical/llm/LingSante-3.1-flash-MLX-MXFP4-BF16"
    f = m / "engineering/inference-engine-v0.3-frozen"
    a = zoo / "benchmarks/medmcqa/experiment-17A-prospective-n200-seed172026/research-archive-v1"
    g = tools / "benchmark-gateway"
    hashes = {
        f / "freeze_manifest.json": "78eb079c41ea5b699f49640302c68bf9304a2c48b6e0d70f06e200a69183bd19",
        a / "archive_sha256.json": "472c8078506ea40fe9488d312d891e8c40c9b2caefa4d457b46e05ca775c46e1",
        g
        / "validated-v01/manifest.json": "84e51f111cecb1df5a41352f9eb069ad2f794979276b6a3aa6857abfb08a45d3",
        g
        / "production-tokenizer-parity.json": "c069368f9e684dc4a4a72bb386d7a3ee86ce271ae314a397afd98016b9b114bc",
        g
        / "cpu-tokenizer-validation.json": "136702cf321eaa94666e95c2c7a050e3159a5ebe5242ff1684d0ee7b21cf9717",
    }
    for p, digest in hashes.items():
        require(sha(p) == digest, p.name)
    frozen = json.loads((f / "freeze_manifest.json").read_bytes())
    archived = checks(f, frozen["archived_artifacts_sha256"])
    metadata = checks(m, frozen["model_metadata_sha256"])
    research = checks(a, json.loads((a / "archive_sha256.json").read_bytes()))
    legacy = checks(
        g / "validated-v01", json.loads((g / "validated-v01/manifest.json").read_bytes())["artifact_sha256"]
    )
    zip_path = tools / "gateway-v02-source-review.zip"
    with zipfile.ZipFile(zip_path) as bundle:
        entries = bundle.namelist()
        for name in entries:
            require(hashlib.sha256(bundle.read(name)).hexdigest() == sha(g / name), "ZIP differs: " + name)
    native = Path.home() / "pravida-mlx-dev/bin/python"
    require(
        subprocess.check_output([native, "-I", "-B", "-m", "pip", "freeze"])
        == (f / "requirements-lock.txt").read_bytes(),
        "Frozen pip freeze mismatch",
    )
    names = ["pravida_medical_server.py", "pravida_medical_server_v03.py", "reasoning_budget.py"]
    require(
        all(sha(tools / n) == sha(f / "engineering" / n) for n in names), "Live launcher/controller drift"
    )
    index = json.loads((m / "model.safetensors.index.json").read_bytes())["weight_map"]
    by_file = {}
    for key, shard in index.items():
        by_file.setdefault(shard, set()).add(key)
    shards = {p.name: p for p in m.glob("*.safetensors")}
    manifest = json.loads((m / "conversion_manifest.json").read_bytes())
    require(
        manifest["complete"]
        and set(shards) == set(by_file) == set(manifest["shards"])
        and len(shards) == 277,
        "Shard/manifest/index mismatch",
    )
    results = []
    for name, file in sorted(shards.items()):
        with file.open("rb") as handle:
            count = int.from_bytes(handle.read(8), "little")
            require(2 <= count <= 16 * 1024**2, "Unexpected safetensors header size")
            raw = handle.read(count)
        require(len(raw) == count, "Truncated safetensors header")
        header = json.loads(raw)
        header.pop("__metadata__", None)
        require(set(header) == by_file[name], "Tensor index mismatch: " + name)
        cursor = 0
        for start, end in sorted(t["data_offsets"] for t in header.values()):
            require(start == cursor and end >= start, "Unaligned tensor offsets: " + name)
            cursor = end
        size = file.stat().st_size
        previous = manifest["shards"][name]
        require(
            size == 8 + count + cursor == previous["bytes"]
            and cursor == previous["tensor_bytes"]
            and set(previous["keys"]) == set(header),
            "Safetensors manifest/header disagreement: " + name,
        )
        results.append(
            {
                "file": name,
                "file_bytes": size,
                "tensor_bytes": cursor,
                "recorded_file_sha256": previous["sha256"],
                "header_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    require(
        sum(r["tensor_bytes"] for r in results) == manifest["total_tensor_bytes"],
        "Tensor byte sum mismatch",
    )
    return {
        "manifest_hashes": {p.name: s for p, s in hashes.items()},
        "source_zip_sha256": sha(zip_path),
        "frozen_archive_members": archived,
        "frozen_model_metadata": metadata,
        "research_archive_members": research,
        "v01_archive_members": legacy,
        "source_zip_members": len(entries),
        "live_source_matches": len(names),
        "frozen_pip_freeze_matches": True,
        "indexed_tensors": len(index),
        "shard_count": len(results),
        "file_bytes": sum(r["file_bytes"] for r in results),
        "shards": results,
        "full_payloads_hashed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
