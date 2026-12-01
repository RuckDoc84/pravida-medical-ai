#!/usr/bin/env bash
# The framework (pravida_eval/) is standard-library only and runs with the repo's Python 3.12 from the repo root.
# Only data acquisition needs third-party packages; they go in a separate venv, never the gateway/engine environments.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PRAVIDA_PY:-python3.12}"
"$PY" -m venv "$REPO/.venv-eval-acquire"
"$REPO/.venv-eval-acquire/bin/pip" install -q -r "$REPO/benchmarks/datasets/requirements-acquire.txt"
echo "acquisition venv ready: $REPO/.venv-eval-acquire"
