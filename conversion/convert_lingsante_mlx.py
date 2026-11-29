import argparse
import hashlib
import json
import os
import shutil
import struct
import time
from pathlib import Path
from functools import lru_cache

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode",
    choices=["pilot", "full"],
    default="pilot"
)
parser.add_argument("--source", required=True, type=Path)
parser.add_argument("--destination", required=True, type=Path)
parser.add_argument("--pilot-directory", type=Path)
cli = parser.parse_args()

src = cli.source.resolve(strict=True)
dst = cli.destination.resolve()
pilot = (cli.pilot_directory or dst.with_name(dst.name + "-pilot")).resolve()
for output in (dst, pilot):
    if output == src or src in output.parents or output in src.parents:
        parser.error("Use a separate destination outside the source tree")
if dst == pilot or dst in pilot.parents or pilot in dst.parents:
    parser.error("Use separate pilot and full destinations")

assert src.is_dir(), src

config_path = src / "config.json"
index_path = src / "model.safetensors.index.json"

config = json.loads(config_path.read_text())

index = json.loads(
    index_path.read_text()
)["weight_map"]

N = config["num_experts"]
L = config["num_hidden_layers"]
H = config["hidden_size"]
I = config["moe_intermediate_size"]
D = config["first_k_dense_replace"]

assert N == 512
assert L == 72
assert H == 4096
assert I == 1280

dst.mkdir(exist_ok=True)

manifest_path = dst / "conversion_manifest.json"

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(16 * 1024**2)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()

def atomic_json(path, value):
    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp.open("w") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    os.replace(temp, path)

identity = {
    "config_sha256": sha256_file(config_path),
    "index_sha256": sha256_file(index_path),
    "converter_version": 1
}

if manifest_path.exists():

    manifest = json.loads(
        manifest_path.read_text()
    )

    assert manifest["source"] == identity, (
        "Source metadata or converter changed"
    )

else:

    manifest = {
        "source": identity,
        "complete": False,
        "shards": {}
    }

    atomic_json(manifest_path, manifest)

@lru_cache(maxsize=153)
def header(shard):

    with (src / shard).open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))

def tensor_info(key):
    _, h = header(index[key])
    return h[key]

def read_raw(key):

    shard = index[key]
    n, h = header(shard)
    info = h[key]

    start, end = info["data_offsets"]

    with (src / shard).open("rb") as f:
        f.seek(8+n+start)
        raw = f.read(end-start)

    assert len(raw) == end-start, key

    return raw

codes = np.arange(256, dtype=np.uint8)

exponent = (
    (codes >> 3) & 15
).astype(np.int32)

mantissa = (
    codes & 7
).astype(np.float32)

lut = np.where(
    exponent == 0,
    mantissa / 8 * 2.0**-6,
    (1 + mantissa / 8) *
    np.exp2(exponent-7.0)
)

lut *= np.where(codes & 128, -1, 1)
lut = lut.astype(np.float32)

lut[
    (exponent == 15) & (mantissa == 7)
] = np.nan

def fp32_to_bf16(x):

    assert x.dtype == np.float32
    assert np.isfinite(x).all()

    bits = np.ascontiguousarray(x).view(
        np.uint32
    )

    rounded = (
        bits + np.uint32(0x7FFF)
        + ((bits >> 16) & 1)
    )

    result = (
        rounded >> 16
    ).astype("<u2")

    assert not np.any(
        (result & 0x7F80) == 0x7F80
    ), "BF16 overflow"

    return result

def convert_tensor(key):

    info = tensor_info(key)
    dtype = info["dtype"]
    shape = info["shape"]

    raw = read_raw(key)

    if dtype in ("BF16", "F32"):

        return dtype, shape, raw

    if dtype == "F8_E4M3":

        packed = np.frombuffer(
            raw, dtype=np.uint8
        ).reshape(shape)

        scale_key = key + "_scale_inv"

        scale_info = tensor_info(scale_key)

        assert scale_info["dtype"] == "F32"

        scales = np.frombuffer(
            read_raw(scale_key),
            dtype="<f4"
        ).reshape(scale_info["shape"])

        assert scales.shape == (
            (shape[0]+127)//128,
            (shape[1]+127)//128
        ), key

        decoded = lut[packed]

        for r in range(scales.shape[0]):
            for c in range(scales.shape[1]):

                decoded[
                    r*128:(r+1)*128,
                    c*128:(c+1)*128
                ] *= scales[r, c]

        converted = fp32_to_bf16(decoded)

        return (
            "BF16",
            shape,
            converted.tobytes()
        )

    raise ValueError((key, dtype))

def shard_valid(name):

    record = manifest["shards"].get(name)

    if record is None:
        return False

    path = dst / name

    if not path.is_file():
        return False

    if path.stat().st_size != record["bytes"]:
        return False

    return (
        sha256_file(path) == record["sha256"]
    )

def write_shard(name, specs, payloads):

    path = dst / name

    temp = dst / (
        name + ".partial"
    )

    h = {
        "__metadata__": {
            "format": "mlx"
        }
    }

    offset = 0

    for key, dtype, shape, size in specs:

        assert key not in h

        h[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [
                offset,
                offset+size
            ]
        }

        offset += size

    encoded = json.dumps(
        h, separators=(",", ":")
    ).encode("utf-8")

    encoded += b" " * (
        (-len(encoded)) % 8
    )

    written = 0

    with temp.open("wb") as f:

        f.write(
            struct.pack("<Q", len(encoded))
        )

        f.write(encoded)

        for data in payloads:

            f.write(data)
            written += len(data)

        assert written == offset, name

        f.flush()
        os.fsync(f.fileno())

    assert temp.stat().st_size == (
        8 + len(encoded) + offset
    )

    digest = sha256_file(temp)

    os.replace(temp, path)

    manifest["shards"][name] = {
        "bytes": path.stat().st_size,
        "tensor_bytes": offset,
        "sha256": digest,
        "keys": [
            item[0] for item in specs
        ]
    }

    atomic_json(manifest_path, manifest)

    print(
        "COMMITTED:", name,
        "| GiB:",
        round(path.stat().st_size/1024**3, 4),
        "| SHA256:", digest[:16],
        flush=True
    )

def expert_bank(layer, projection):

    name = (
        f"model-layer{layer:02d}-"
        f"{projection}.safetensors"
    )

    if shard_valid(name):
        print("VERIFIED EXISTING:", name)
        return

    rows, cols = (
        (H, I)
        if projection == "down_proj"
        else (I, H)
    )

    prefix = (
        f"model.layers.{layer}."
        f"mlp.switch_mlp.{projection}"
    )

    w_shape = (N, rows, cols//8)
    s_shape = (N, rows, cols//32)

    w_size = N*rows*cols//2
    s_size = N*rows*cols//32

    specs = [
        (
            prefix + ".weight",
            "U32",
            w_shape,
            w_size
        ),
        (
            prefix + ".scales",
            "U8",
            s_shape,
            s_size
        )
    ]

    def payloads():

        for suffix in [
            ".weight",
            ".weight_scale_inv"
        ]:

            for e in range(N):

                key = (
                    f"model.layers.{layer}."
                    f"mlp.experts.{e}."
                    f"{projection}{suffix}"
                )

                info = tensor_info(key)

                if suffix == ".weight":

                    assert info["dtype"] == "I8"

                    assert info["shape"] == [
                        rows, cols//2
                    ]

                else:

                    assert (
                        info["dtype"] == "F8_E8M0"
                    )

                    assert info["shape"] == [
                        rows, cols//32
                    ]

                yield read_raw(key)

    write_shard(
        name, specs, payloads()
    )

def dense_shard(name, keys):

    if shard_valid(name):
        print("VERIFIED EXISTING:", name)
        return

    specs = []

    for key in keys:

        info = tensor_info(key)
        dtype = info["dtype"]
        shape = info["shape"]

        if dtype == "F8_E4M3":
            dtype = "BF16"

        assert dtype in ("BF16", "F32"), key

        size = int(np.prod(shape)) * (
            2 if dtype == "BF16" else 4
        )

        specs.append(
            (key, dtype, shape, size)
        )

    def payloads():

        for key, dtype, shape, size in specs:

            actual_dtype, actual_shape, raw = (
                convert_tensor(key)
            )

            assert actual_dtype == dtype
            assert actual_shape == shape
            assert len(raw) == size

            yield raw

    write_shard(
        name, specs, payloads()
    )

def convert_layer(layer):

    start = time.perf_counter()

    prefix = f"model.layers.{layer}."

    keys = [
        key for key in sorted(index)
        if key.startswith(prefix)
        and ".mlp.experts." not in key
        and not key.endswith("_scale_inv")
    ]

    dense_shard(
        f"model-layer{layer:02d}-dense.safetensors",
        keys
    )

    if layer >= D:

        for projection in [
            "gate_proj",
            "up_proj",
            "down_proj"
        ]:

            expert_bank(
                layer, projection
            )

    print(
        "LAYER COMPLETE:", layer,
        "| Seconds:",
        round(time.perf_counter()-start, 2),
        flush=True
    )

def file_tensor_hash(path, key):

    with path.open("rb") as f:

        n = struct.unpack(
            "<Q", f.read(8)
        )[0]

        h = json.loads(f.read(n))

        info = h[key]

        start, end = info["data_offsets"]

        f.seek(8+n+start)

        remaining = end-start

        digest = hashlib.sha256()

        while remaining:

            block = f.read(
                min(remaining, 16*1024**2)
            )

            assert block

            digest.update(block)
            remaining -= len(block)

    return (
        info["dtype"],
        info["shape"],
        digest.hexdigest()
    )

def verify_pilot(layer):

    for projection in [
        "gate_proj",
        "up_proj",
        "down_proj"
    ]:

        original = pilot / (
            f"layer{layer:02d}-"
            f"{projection}.safetensors"
        )

        converted = dst / (
            f"model-layer{layer:02d}-"
            f"{projection}.safetensors"
        )

        assert original.exists(), original

        prefix = (
            f"model.layers.{layer}."
            f"mlp.switch_mlp.{projection}"
        )

        for suffix in [
            ".weight", ".scales"
        ]:

            key = prefix + suffix

            assert (
                file_tensor_hash(original, key)
                == file_tensor_hash(converted, key)
            ), key

            print(
                "EXACT PILOT MATCH:", key,
                flush=True
            )

def finalize():

    expected = (
        L + (L-D)*3 + 1
    )

    assert len(
        manifest["shards"]
    ) == expected

    weight_map = {}
    total_size = 0

    for name, record in sorted(
        manifest["shards"].items()
    ):

        total_size += record["tensor_bytes"]

        for key in record["keys"]:

            assert key not in weight_map
            weight_map[key] = name

    output_config = dict(config)

    output_config.pop(
        "quantization_config", None
    )

    output_config.pop("auto_map", None)
    output_config.pop("model_file", None)

    output_config.update({
        "num_nextn_predict_layers": 0,
        "quantize_activations": False,
        "quantization": {
            "group_size": 32,
            "bits": 4,
            "mode": "mxfp4"
        }
    })

    atomic_json(
        dst / "source_config.json",
        config
    )

    atomic_json(
        dst / "model.safetensors.index.json",
        {
            "metadata": {
                "total_size": total_size
            },
            "weight_map": weight_map
        }
    )

    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "generation_config.json"
    ]:

        if (src / name).is_file():

            shutil.copy2(
                src / name,
                dst / name
            )

    atomic_json(
        dst / "config.json",
        output_config
    )

    manifest["complete"] = True
    manifest["total_tensor_bytes"] = total_size

    atomic_json(manifest_path, manifest)

    print("\n=== FULL CONVERSION SUMMARY ===")
    print("Output shards:", expected)
    print("Output tensors:", len(weight_map))
    print("Tensor GiB:", total_size/1024**3)
    print("Destination:", dst)
    print("FINAL STATUS: CONVERSION COMPLETE")

print("=== EXPERIMENT 13 ===")
print("Mode:", cli.mode)
print("Source:", src)
print("Destination:", dst)
print("GPU operations: NONE")
print(
    "Free disk GiB:",
    shutil.disk_usage(dst).free/1024**3
)

if cli.mode == "pilot":

    for layer in [4, 7]:

        convert_layer(layer)
        verify_pilot(layer)

    print("\n=== PILOT SUMMARY ===")
    print("Representative layers: 2")
    print("Expert tensor matches: 12/12")
    print("Committed shards:",
          len(manifest["shards"]))
    print("Original checkpoint unchanged")
    print("FINAL STATUS: PRODUCTION PILOT PASSED")

else:

    for layer in range(L):

        convert_layer(layer)

    global_keys = [
        key for key in sorted(index)
        if not key.startswith("model.layers.")
        and not key.endswith("_scale_inv")
    ]

    dense_shard(
        "model-global.safetensors",
        global_keys
    )

    finalize()
