import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from collections import Counter
from functools import lru_cache

from transformers import AutoTokenizer

parser = argparse.ArgumentParser(description="Validate the converted checkpoint against its upstream source")
parser.add_argument("--source", required=True, type=Path)
parser.add_argument("--destination", required=True, type=Path)
cli = parser.parse_args()
src, dst = cli.source.resolve(strict=True), cli.destination.resolve(strict=True)

start = time.perf_counter()

manifest = json.loads(
    (dst / "conversion_manifest.json").read_text()
)

config = json.loads(
    (dst / "config.json").read_text()
)

source_config = json.loads(
    (src / "config.json").read_text()
)

source_index = json.loads(
    (src / "model.safetensors.index.json").read_text()
)["weight_map"]

output_index = json.loads(
    (dst / "model.safetensors.index.json").read_text()
)

weight_map = output_index["weight_map"]

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(32 * 1024**2)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()

def read_header(path):

    with path.open("rb") as f:

        n = struct.unpack("<Q", f.read(8))[0]

        assert n <= 100_000_000

        h = json.loads(f.read(n))

    h.pop("__metadata__", None)

    return n, h

@lru_cache(maxsize=153)
def source_header(name):

    return read_header(src / name)[1]

print("=== EXPERIMENT 14A ===")
print("COMPREHENSIVE CHECKPOINT INTEGRITY AUDIT")

print("\nSTAGE 1: MANIFEST AND CONFIGURATION")

assert manifest["complete"] is True
assert len(manifest["shards"]) == 277

assert config["num_hidden_layers"] == 72
assert config["num_experts"] == 512
assert config["hidden_size"] == 4096
assert config["num_experts_per_tok"] == 8
assert config["num_nextn_predict_layers"] == 0

assert config["quantization"]["mode"] == "mxfp4"
assert config["quantization"]["bits"] == 4
assert config["quantization"]["group_size"] == 32

assert "quantization_config" not in config

for key, value in source_config.items():

    if key not in {
        "quantization_config",
        "quantization",
        "quantize_activations",
        "num_nextn_predict_layers",
        "auto_map",
        "model_file"
    }:

        assert config.get(key) == value, key

assert sha256(src / "config.json") == (
    manifest["source"]["config_sha256"]
)

assert sha256(
    src / "model.safetensors.index.json"
) == manifest["source"]["index_sha256"]

print("CONFIGURATION: PASS")
print("SOURCE METADATA IDENTITY: PASS")

print("\nSTAGE 2: SHARD INTEGRITY")

actual_files = {
    p.name for p in dst.glob("*.safetensors")
}

assert actual_files == set(manifest["shards"])

assert not list(dst.glob("*.partial"))

dtype_sizes = {
    "U32": 4,
    "U8": 1,
    "BF16": 2,
    "F32": 4
}

headers = {}
actual_map = {}
dtype_counts = Counter()
dtype_bytes = Counter()
total_bytes = 0

for i, (name, record) in enumerate(
    sorted(manifest["shards"].items()), 1
):

    path = dst / name

    assert path.stat().st_size == record["bytes"]

    assert sha256(path) == record["sha256"], name

    n, h = read_header(path)

    assert set(h) == set(record["keys"])

    offset = 0

    for key, info in sorted(
        h.items(),
        key=lambda item: item[1]["data_offsets"][0]
    ):

        dtype = info["dtype"]
        shape = info["shape"]
        a, b = info["data_offsets"]

        assert dtype in dtype_sizes
        assert a == offset

        size = math.prod(shape) * dtype_sizes[dtype]

        assert b-a == size, key
        assert key not in actual_map

        actual_map[key] = name
        headers[key] = info

        dtype_counts[dtype] += 1
        dtype_bytes[dtype] += size

        offset = b

    assert offset == record["tensor_bytes"]

    assert path.stat().st_size == 8+n+offset

    total_bytes += offset

    if i % 10 == 0 or i == 277:

        print(
            "Verified shards:", i, "/ 277",
            "| GiB:", round(total_bytes/1024**3, 3),
            flush=True
        )

assert actual_map == weight_map

assert len(actual_map) == 1798

assert total_bytes == (
    output_index["metadata"]["total_size"]
)

assert total_bytes == manifest["total_tensor_bytes"]

print("ALL SHARD HASHES: PASS")
print("SAFETENSORS STRUCTURE: PASS")
print("CHECKPOINT INDEX: PASS")

print("\nSTAGE 3: SOURCE TENSOR COVERAGE")

expected = {}
source_main = 0
excluded_mtp = 0
folded_fp8_scales = 0

for key, shard in source_index.items():

    parts = key.split(".")

    if key.startswith("model.layers."):

        layer = int(parts[2])

        if layer >= 72:

            excluded_mtp += 1
            continue

    source_main += 1

    if ".mlp.experts." in key:

        layer = int(parts[2])
        expert = int(parts[5])
        projection = parts[6]

        assert 4 <= layer < 72
        assert 0 <= expert < 512

        assert projection in {
            "gate_proj", "up_proj", "down_proj"
        }

        rows, cols = (
            (4096, 1280)
            if projection == "down_proj"
            else (1280, 4096)
        )

        prefix = (
            f"model.layers.{layer}."
            f"mlp.switch_mlp.{projection}"
        )

        info = source_header(shard)[key]

        if key.endswith(".weight"):

            assert info["dtype"] == "I8"
            assert info["shape"] == [rows, cols//2]

            expected[prefix + ".weight"] = (
                "U32", [512, rows, cols//8]
            )

        elif key.endswith(".weight_scale_inv"):

            assert info["dtype"] == "F8_E8M0"
            assert info["shape"] == [rows, cols//32]

            expected[prefix + ".scales"] = (
                "U8", [512, rows, cols//32]
            )

        else:

            raise ValueError(key)

        continue

    if key.endswith("_scale_inv"):

        base = key.removesuffix("_scale_inv")

        assert base in source_index

        info = source_header(
            source_index[base]
        )[base]

        assert info["dtype"] == "F8_E4M3"

        folded_fp8_scales += 1
        continue

    info = source_header(shard)[key]

    dtype = info["dtype"]

    if dtype == "F8_E4M3":
        dtype = "BF16"

    assert dtype in {"BF16", "F32"}

    expected[key] = (dtype, info["shape"])

assert set(expected) == set(headers), (
    set(expected) - set(headers),
    set(headers) - set(expected)
)

for key, (dtype, shape) in expected.items():

    assert headers[key]["dtype"] == dtype, key
    assert headers[key]["shape"] == shape, key

assert dtype_counts["U32"] == 204
assert dtype_counts["U8"] == 204

print("Source main-model tensors:", source_main)
print("Excluded MTP tensors:", excluded_mtp)
print("Folded FP8 scales:", folded_fp8_scales)
print("Output tensor coverage: 100%")
print("Expert banks: 204 / 204")
print("SOURCE COVERAGE AND DIMENSIONS: PASS")

print("\nSTAGE 4: TOKENIZER VALIDATION")

original_tokenizer = AutoTokenizer.from_pretrained(
    str(src),
    local_files_only=True,
    trust_remote_code=False
)

converted_tokenizer = AutoTokenizer.from_pretrained(
    str(dst),
    local_files_only=True,
    trust_remote_code=False
)

assert original_tokenizer.get_vocab() == (
    converted_tokenizer.get_vocab()
)

assert original_tokenizer.special_tokens_map == (
    converted_tokenizer.special_tokens_map
)

assert original_tokenizer.chat_template == (
    converted_tokenizer.chat_template
)

prompts = [
    "What is the capital of France?",
    "Explain the differential diagnosis of knee pain.",
    "Interpret elevated serum creatine kinase.",
    "Explain the clinical significance of HbA1c."
]

for prompt in prompts:

    a = original_tokenizer.encode(prompt)
    b = converted_tokenizer.encode(prompt)

    assert a == b
    assert max(b) < config["vocab_size"]

    print("TOKENIZATION MATCH:", prompt)

messages = [
    {
        "role": "user",
        "content": prompts[1]
    }
]

a = original_tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

b = converted_tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

assert a == b

print("Vocabulary entries:", len(converted_tokenizer))
print("CHAT TEMPLATE: PASS")
print("TOKENIZER COMPATIBILITY: PASS")

print("\nSTAGE 5: STORAGE ACCOUNTING")

for dtype in sorted(dtype_counts):

    print(
        dtype,
        "| Tensors:", dtype_counts[dtype],
        "| GiB:", round(dtype_bytes[dtype]/1024**3, 6)
    )

print("\n=== EXPERIMENT 14A SUMMARY ===")
print("Verified shards:", len(actual_files))
print("Verified output tensors:", len(headers))
print("Verified expert banks:", dtype_counts["U32"])
print("Checkpoint GiB:", total_bytes/1024**3)
print("Nominal 512 GiB headroom:", 512-total_bytes/1024**3)
print("Elapsed seconds:", round(time.perf_counter()-start, 2))
print("Original checkpoint unchanged")
print("GPU operations: NONE")
print("FINAL STATUS: CHECKPOINT INTEGRITY AUDIT PASSED")
