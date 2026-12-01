"""Capture hardware/OS/software provenance for run manifests. Read-only commands only."""

from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata


def _cmd(*a) -> str | None:
    try:
        return subprocess.run(a, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def capture(packages=("mlx", "mlx-lm", "mlx_lm", "llama_cpp_python", "transformers", "torch")) -> dict:
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "node_hash_only": None,
        "packages": {},
    }
    for p in packages:
        try:
            env["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    if sys.platform == "darwin":
        env["macos"] = _cmd("sw_vers")
        env["cpu_brand"] = _cmd("sysctl", "-n", "machdep.cpu.brand_string")
        env["hw_memsize_bytes"] = _cmd("sysctl", "-n", "hw.memsize")
        env["hw_model"] = _cmd("sysctl", "-n", "hw.model")
    else:
        env["uname"] = _cmd("uname", "-a")
    return env
