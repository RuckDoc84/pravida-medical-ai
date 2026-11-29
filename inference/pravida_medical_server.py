import gc
import os
import sys
import time
import json
import inspect
import importlib
from pathlib import Path

import mlx.core as mx

server = importlib.import_module("mlx_lm.server")

GIB = 1024 ** 3

MODEL = Path(os.environ["PRAVIDA_MODEL_DIR"]).expanduser().resolve(strict=True)
READY = Path(os.environ["PRAVIDA_READY_FILE"]).expanduser().absolute()

READY.unlink(missing_ok=True)

assert MODEL.is_dir(), "Model directory not found"

manifest = json.loads(
    (MODEL / "conversion_manifest.json").read_text()
)

assert manifest.get("complete"), "Conversion incomplete"

original_load = server.load

def staged_load(path, *args, **kwargs):

    requested = Path(path).resolve()

    if requested != MODEL:
        raise ValueError("Only the validated LingSante checkpoint is allowed")

    if kwargs.get("adapter_path") is not None:
        raise ValueError("Adapters are disabled")

    kwargs["lazy"] = True
    kwargs["trust_remote_code"] = False

    print("\n=== PRAVIDA STAGED MODEL LOADING ===", flush=True)
    print("Checkpoint:", requested, flush=True)

    mx.clear_cache()
    mx.reset_peak_memory()

    start = time.perf_counter()

    result = original_load(str(requested), *args, **kwargs)

    model = result[0]
    tokenizer = result[1]

    assert len(model.layers) == 72

    for i, layer in enumerate(model.layers):

        mx.eval(layer.parameters())
        mx.synchronize()
        mx.clear_cache()

        if (i + 1) % 8 == 0 or i == 71:

            print(
                "Layers resident:", i + 1, "/ 72",
                "| Active GiB:",
                round(mx.get_active_memory() / GIB, 3),
                "| Elapsed:",
                round(time.perf_counter() - start, 1),
                flush=True
            )

    mx.eval(model.parameters())
    mx.synchronize()
    mx.clear_cache()

    resident = mx.get_active_memory() / GIB

    assert 300 < resident < 310, (
        f"Unexpected resident memory: {resident}"
    )

    print("\n=== MODEL MATERIALIZATION COMPLETE ===")
    print("Resident GiB:", resident)
    print("Peak GiB:", mx.get_peak_memory() / GIB)
    print("Loading seconds:", time.perf_counter() - start)

    print(
        "Tokenizer thinking support:",
        getattr(tokenizer, "has_thinking", None)
    )

    for thinking in [False, True]:

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Test"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking
        )

        print(
            "Thinking:", thinking,
            "| Template:", repr(prompt)
        )

    print("STAGED LOADING: PASS", flush=True)

    return result

server.load = staged_load

original_provider_load = server.ModelProvider.load

def restricted_provider_load(
    self,
    model_path,
    adapter_path=None,
    draft_model_path=None
):

    if model_path not in (
        "default_model",
        str(MODEL)
    ):
        raise ValueError("Requested model is not permitted")

    if adapter_path is not None:
        raise ValueError("Adapters are disabled")

    if draft_model_path not in (None, "default_model"):
        raise ValueError("Draft models are disabled")

    result = original_provider_load(
        self,
        "default_model",
        None,
        "default_model"
    )

    self.is_batchable = False

    return result

server.ModelProvider.load = restricted_provider_load

original_load_default = server.ModelProvider.load_default

def load_default_and_mark_ready(self):

    original_load_default(self)

    assert self.model is not None

    report = {
        "status": "model_loaded",
        "model": str(MODEL),
        "device": mx.device_info()["device_name"],
        "resident_gib": mx.get_active_memory() / GIB,
        "peak_gib": mx.get_peak_memory() / GIB,
        "batching": False,
        "cross_request_cache": False,
        "timestamp": time.time()
    }

    READY.write_text(json.dumps(report, indent=2))

    print("\nMODEL READY:", READY, flush=True)

server.ModelProvider.load_default = load_default_and_mark_ready

cache_class = server.LRUPromptCache

def no_cache_fetch(self, model, tokens):
    return None, tokens

def no_cache_insert(self, *args, **kwargs):
    return None

cache_class.fetch_nearest_cache = no_cache_fetch
cache_class.insert_cache = no_cache_insert

print("=" * 72)
print("PRAVIDA MEDICAL INFERENCE ENGINE v0.2")
print("EXPERIMENT 16F.3")
print("=" * 72)

print("Device:", mx.device_info()["device_name"])
print("Model:", MODEL)
print("Host: 127.0.0.1")
print("Port: 8080")
print("Continuous batching: DISABLED")
print("Cross-request cache: DISABLED")
print("External access: DISABLED")
print("Package source files modified: NO")
print("Model weights modified: NO")

sys.argv = [
    "mlx_lm.server",
    "--model", str(MODEL),
    "--host", "127.0.0.1",
    "--port", "8080",
    "--temp", "0.0",
    "--max-tokens", "2048",
    "--prefill-step-size", "256",
    "--chat-template-args", '{"enable_thinking": false}'
]

try:
    server.main()
finally:
    READY.unlink(missing_ok=True)
