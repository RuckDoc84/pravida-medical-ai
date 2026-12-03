#!/usr/bin/env bash
# Download at pinned revisions into the Model Zoo benchmark dir, convert, and verify hashes against the committed
# manifest. Downloads DATA ONLY; nothing downloaded is executed. No model inference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"; source "$HERE/config.env"
APY="$REPO/.venv-eval-acquire/bin/python"
PY="$APY" "$REPO/benchmarks/datasets/fetch_raw.sh" "$PRAVIDA_RAW_DIR"
mkdir -p "$PRAVIDA_BENCHMARK_DIR/manifests"
"$APY" "$REPO/benchmarks/datasets/acquire_and_verify.py" --raw-dir "$PRAVIDA_RAW_DIR" \
      --benchmark-dir "$PRAVIDA_BENCHMARK_DIR" --manifest-out "$PRAVIDA_BENCHMARK_DIR/manifests/data_manifest.mac.json"
# normalized files + cohorts must be byte-identical to what was verified on the build box
cd "$REPO" && PRAVIDA_BENCHMARK_DIR="$PRAVIDA_BENCHMARK_DIR" "${PRAVIDA_PY:-python3.12}" -m unittest -v \
  tests.test_eval_repo_files.RealDataTests
echo "DATA VERIFIED"
