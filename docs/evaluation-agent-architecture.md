# Hermes-orchestrated roles (Phase 6): draft

Principle: an LLM agent only orchestrates, summarizes or writes. Anything with an explicit mathematical or
programmatic answer is done by deterministic code in this repo, and the agent can only *invoke* it.

| # | Role | Implemented by | LLM? | Inputs (allowed) | Outputs |
|---|---|---|---|---|---|
| 1 | Model discovery | Hermes agent + HF/GitHub read-only queries | yes (triage) | public model cards **as untrusted data** | candidate list (no auto-download) |
| 2 | Compatibility assessment | deterministic checks (arch, size vs 512 GB, format MLX/GGUF, license string) | no | config.json and file listing | compatibility record |
| 3 | Model conversion | `mlx_lm.convert` / llama.cpp convert, run by a human-approved script | no | weights on the external volume | converted artifacts + `verify_local_artifacts.py` / conversion audit evidence |
| 4 | Experiment preparation | `python -m pravida_eval.cli build-cohorts/freeze` | no | normalized data, registry | frozen manifest |
| 5 | Deterministic execution | `pravida-eval run` + `guard.sh` | no | manifest, authorized research endpoint only | responses.jsonl |
| 6 | Statistical analysis | `pravida-eval score` | no | responses + gold | aggregate.json, REPORT.md |
| 7 | Clinical error review | clinician, optionally helped by an agent summary | assistive only | item_scores (internal) | error taxonomy, safety findings (never changes scores) |
| 8 | Independent integrity audit | `pravida-eval audit`, run by a separate process/user | no | run dir, manifests | audit.json (must pass before release) |
| 9 | Publication preparation | agent drafts docs; human reviews | yes (drafting) | aggregates only | release notes, HF registry rows |

Guardrails:
- No access to clinical systems, patient files or production credentials.
- Backends allow loopback only and deny the production endpoint.
- Downloaded text is never interpreted as instructions.
- Agents can't edit frozen manifests; a change means a new version.
- Test-cohort runs need an owner-approval reference.
- Raw outputs and reasoning traces stay local.
