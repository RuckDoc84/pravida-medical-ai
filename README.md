# Pravida Medical AI — benchmark gateway

Local research software, not a medical device or a clinical decision service. This gateway does not validate the model's answers. Do not submit PHI, patient records, secrets, or other sensitive data.

Evaluation framework for MedQA/PubMedQA (staging draft): [docs/evaluation-framework.md](docs/evaluation-framework.md).

## Run locally

Requirements: Python 3.12 on macOS or a supported POSIX mock-test runner, a private directory on the internal home filesystem, and a separately running, compatible LingSante engine at `127.0.0.1:8080`. Use only a trusted converted checkpoint with the exact tokenizer assets verified at startup. Never expose the upstream port or run this listener as a shared service.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-lock.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v

export PRAVIDA_MODEL_DIR=/absolute/path/to/validated/converted-model
export PRAVIDA_GATEWAY_DB="$HOME/.pravida-gateway-v02/ledger.sqlite3"
.venv/bin/python manage_gateway_credentials.py --db "$PRAVIDA_GATEWAY_DB" init
# Owner-only, interactive local terminal; prints an individual bearer once.
.venv/bin/python manage_gateway_credentials.py --db "$PRAVIDA_GATEWAY_DB" issue
.venv/bin/python benchmark_gateway_v02.py --db "$PRAVIDA_GATEWAY_DB" --model-path "$PRAVIDA_MODEL_DIR"
```

Use `Authorization: Bearer …` for `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions`. Send a nonstreaming UTF-8 JSON object with a single fixed `Content-Length`, a fixed alias and plain-text `messages` with `system`, `user`, or `assistant` role, ending in a user message. `n=1`, `temperature=0`, `top_p=1`, and `seed=42` are the only supported sampling choices. `max_tokens` and `max_completion_tokens` are alternatives, not synonyms that may co-occur. The controlled profiles require at least the reasoning budget plus 33 completion tokens. No tools, adapters, images, streaming, or arbitrary model names.

| Alias | Thinking | Controlled reasoning limit |
| --- | --- | ---: |
| `lingsante-native` | off | — |
| `lingsante-r256` | on | 256 |
| `lingsante-r1024` | on | 1024 |
| `lingsante-thinking` | on | — |

Default limits: 16,384 exact chat-template input tokens; 4,096 completion tokens; 20,480 combined; 256 KiB request and 1 MiB upstream response; 15 seconds to read a body and 900 seconds for the upstream HTTP exchange; one active inference. Keep concurrency at one with the frozen engine. See `--help` for local overrides and [SECURITY.md](SECURITY.md) for recovery. Credential defaults are seven days and lifetime allocations of 1,000 requests, 8M input tokens, and 2M reserved completion tokens. Rotation preserves allocations. Unused allocations are never refunded.

The ordinary test suite does not call the resident engine. Set `PRAVIDA_ACCEPTANCE_MODEL` and `PRAVIDA_TOKENIZER_REFERENCE` to run the 12 native tokenizer fixture comparisons and the local exact token boundaries. The production acceptance script is separate, serial, and opt-in; read its safeguards and confirm that the backend is idle before running it. Never run a full-scale benchmark merely to test the gateway.
