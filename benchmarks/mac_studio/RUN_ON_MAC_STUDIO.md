# Running Experiments 18A/18B on the Mac Studio (dev pilot)

The scripts here are **read-only** with respect to production. They never start, stop, signal or reconfigure the
resident engine on `127.0.0.1:8080` or the gateway, and they never open a connection to `:8080`. The only
inference path is the research gateway [`benchmark_gateway_v02.py`](../../benchmark_gateway_v02.py) on
`127.0.0.1:8081`, authenticated with a bearer you issue yourself. Background on the framework and the code facts
it relies on: [evaluation framework](../../docs/evaluation-framework.md).

## 0. Before anything (owner)

- Confirm that no HospitalBench, gateway acceptance (`production_acceptance.py`), MedMCQA or conversion/audit
  workload is scheduled. `guard.sh` checks for these, but it can only detect what it knows about.
- Start or confirm the gateway the way you normally do (README "Run locally"). Record its flags, especially
  `--max-completion`. These scripts do not start it.
- Issue a credential sized to the pilot in an interactive terminal (SECURITY.md):

  ```sh
  .venv/bin/python manage_gateway_credentials.py --db "$PRAVIDA_GATEWAY_DB" issue --requests 300 --completions 400000 --valid-seconds 172800
  ```

  The pilot needs 240 requests and 272,800 allocated completion tokens at the default caps. Then save the bearer
  without it touching argv or shell history: run `umask 077; cat > ~/.pravida-eval/gateway.bearer`, paste the
  bearer, then press Enter and Ctrl-D. `preflight.sh` refuses a bearer file that is not mode 600.

## 1. Configure (once)

```sh
cd <repo>; git checkout staging/eval-framework-v0.1
mkdir -p ~/.pravida-eval && chmod 700 ~/.pravida-eval
cp benchmarks/mac_studio/config.example.env benchmarks/mac_studio/config.env      # gitignored
cp benchmarks/mac_studio/backend.gateway.example.json ~/.pravida-eval/backend.json
cp benchmarks/mac_studio/model_ref.example.json ~/.pravida-eval/model_ref.json
```

Then fill in the placeholders:
- `PRAVIDA_ZOO` (Model Zoo root);
- `bearer_file`;
- `gateway_max_completion` (must equal the gateway's `--max-completion`);
- `freeze_manifest_sha256` and `server_launch_flags` in `model_ref.json`.

The framework is standard-library only and runs with the repo's Python 3.12. Only data acquisition needs extra
packages: run `benchmarks/mac_studio/setup_env.sh`, which creates `.venv-eval-acquire` and does not touch the
gateway or engine environments.

## 2. Acquire and verify data (network, no inference)

```sh
benchmarks/mac_studio/acquire_data.sh
```

This downloads at pinned revisions into `$PRAVIDA_BENCHMARK_DIR/raw`, converts the data, and checks that the
normalized files and frozen cohorts are byte-identical to
[`data_manifest.json`](../datasets/data_manifest.json). Stop if it does not print `DATA VERIFIED`.

## 3. Preflight (read-only)

```sh
benchmarks/mac_studio/preflight.sh
```

Exit 0 means clear. Exit 10 means busy and lists the reason. Exit 11 means a config problem. `guard.sh` checks:

1. **Python processes from the repository's own busy list** (`production_acceptance.py:33-36`):
   - `run_medmcqa_*`, `audit_medmcqa_*`, `medmcqa_*`, `benchmark_*` (except the gateway itself);
   - `test_gateway_production`, `production_acceptance`;
   - `convert_lingsante_mlx`, `audit_lingsante_mlx`, `verify_local_artifacts`;
   - plus `PRAVIDA_EXTRA_BUSY_PATTERNS`.
2. **Clients on :8080 other than the gateway.** Any established TCP client connection to `:8080`, read with `lsof`
   only.
3. **Authorized gateway `/health`.** Busy if `busy=true`, or if the status is not `ok` (`review_required`).
4. **A `HOLD` file** in the benchmark dir.

**HospitalBench:** its runner is not identified yet (see the
[HospitalBench README](../hospitalbench/README.md)). Add its process name to `PRAVIDA_EXTRA_BUSY_PATTERNS` once it
is known. If it reaches the model through the same gateway, check 3 and the gateway's single request slot already
stop our run: a 429 "Inference server busy" ends the run without recording the item.

## 4. Dev pilot (20 dev items × 6 profiles × 2 benchmarks)

```sh
benchmarks/mac_studio/run_dev_pilot.sh
```

The pilot runs in five steps:
1. Preflight.
2. Synthetic tests.
3. Environment capture.
4. For each of 18A and 18B: freeze a dev manifest (which rejects any profile the gateway would refuse), then run
   with the guard checked between items, then score and audit.
5. Project the 200-item compute budget from the measured latencies.

To stop safely, `touch <run_dir>/STOP`. The current request finishes, nothing else is sent, and running the same
command again resumes.

**Send back** (no credentials, no item text):
- `preflight.txt`;
- `environment.json`;
- `estimate_*.json`;
- `run_dev_*/results/aggregate.json`;
- `run_dev_*/results/audit.json`.

**Keep local** unless reviewed: `responses.jsonl` (model outputs) and `events.jsonl`.

**Also check** (by hand or with the agent):
- **Determinism:** rerun 5 dev items and compare their `content_sha256`.
- **Rejections:** the per-profile 502/`missing` rate.
- **Truncation:** the truncation rate for P1 (cap 32) and C2 (cap 289).

## 5. Not covered by these scripts

- **The 200-item test cohorts.** They need owner approval of a written schedule based on the pilot's measured
  latency, and `run --owner-approval-ref`.
- **The direct-engine path** (`pravida_engine_v03_direct`). It is disabled unless the owner sets
  `owner_authorized_direct_engine: true`.
- **Any change to the engine, gateway flags, credentials policy or Tailscale/HTTPS routes.**
