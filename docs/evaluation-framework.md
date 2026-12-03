# Evaluation framework (Experiments 18A MedQA / 18B PubMedQA) — staging v0.1

**Status: staging draft, not reviewed. Nothing here is a result.** Reproducibility takes priority over scores.
The core package [`pravida_eval/`](../pravida_eval) uses only the Python standard library, so parsing, scoring and
statistics are deterministic and auditable. Model calls go through the research gateway
[`benchmark_gateway_v02.py`](../benchmark_gateway_v02.py). The framework never starts, stops or reconfigures the
resident engine.

| Path | Contents |
|---|---|
| `pravida_eval/` | data conversion, prompts, backends, cohorts, frozen manifests, scheduler, parsers, scoring, statistics, audit, registry, CLI |
| [`benchmarks/datasets/`](../benchmarks/datasets/DATASETS.md) | pinned acquisition, hash verification, data provenance manifest |
| [`benchmarks/medqa/`](../benchmarks/medqa/README.md), [`benchmarks/pubmedqa/`](../benchmarks/pubmedqa/README.md) | frozen cohort ID lists and protocol drafts. IDs and hashes only, no item text |
| [`benchmarks/mac_studio/`](../benchmarks/mac_studio/RUN_ON_MAC_STUDIO.md) | read-only preflight and overlap guard, dev-pilot runner |
| `registry/models.json` | append-only model registry |
| `tests/test_eval_*.py` | synthetic and mock tests, no benchmark data needed. Real-data checks are skipped unless `PRAVIDA_BENCHMARK_DIR` is set |

Background reading: [harness review](evaluation-harness-review.md), [agent architecture](evaluation-agent-architecture.md).

## What the repository code establishes (develop @ 50a5430)

| Question | Answer from code |
|---|---|
| Thinking / reasoning-budget request fields | None. The gateway selects the profile by **model alias** (`benchmark_gateway_v02.py:24-29`): `lingsante-native` (thinking off), `lingsante-r256` / `lingsante-r1024` (thinking on, controller budget 256/1024), `lingsante-thinking` (thinking on, no controller). Clients may send only `model, messages, max_tokens \| max_completion_tokens, temperature, seed, stream, top_p, n` (`:30-42`; anything else is rejected at `:171`). |
| Template toggle | Gateway → engine payload: `chat_template_kwargs: {"enable_thinking": <bool>}` plus `reasoning_budget` for controlled aliases (`:207-218`). The engine requires `enable_thinking=true` for a budget and limits it to 0..4096 (`inference/pravida_medical_server_v03.py:45-89`). The template text is **not in the repo**; only its hash is (`gateway_tokenizer.py:9`). |
| Cap enforcement, reasoning counted? | **Yes, reasoning counts.** The cap becomes engine `max_tokens` (`:212`). The controller counts every generated token after the prompt (`inference/reasoning_budget.py:43`), blocks EOS while reasoning is open (`:94-104`) and forces `</think>` once `generated >= budget` (`:65-92`). Controlled aliases need cap ≥ budget+33, i.e. 1 closing token + 32 answer tokens (`benchmark_gateway_v02.py:199-206`). Cap ≤ `--max-completion` (default 4096; `:440`). |
| Sampling | Must be n=1, seed=42, temperature=0, top_p=1 (`:188-196`). No streaming (`:186`). The last message must be from the user (`:186`). |
| Response | Content and usage only. Reasoning text and reasoning-token counts are **not returned** (`:294-307`). Content containing `<think>`, tracebacks or path-like strings → 502 (`:44-47`, `:278`). Upstream prompt caching must be 0 (`:291`). |
| Hosts / ports | Engine: `mlx_lm.server --host 127.0.0.1 --port 8080 --max-tokens 2048`, default `enable_thinking: false` (`inference/pravida_medical_server.py:201-210`, run by v0.3 via `runpy`, `_v03.py:16,431`). Gateway: `127.0.0.1:8081` (`benchmark_gateway_v02.py:437,457`) → upstream `127.0.0.1:8080` (`:23`). |
| Auth | Bearer on every route, including `/health` (`:320-330,340-350`). Credentials are issued interactively with `manage_gateway_credentials.py issue` (TTY only, SECURITY.md). Defaults: 1000 requests, 8M input tokens, 2M completion tokens, 7 days (`manage_gateway_credentials.py:20-26`). The full cap is debited per request (SECURITY.md). |
| Concurrency | 1 simultaneous request (`:61`). Minimum 0.25 s between admissions (`:386`). A second client gets 429 "Inference server busy" (`gateway_security.py:263`). |

## Profiles (`pravida_eval/prompts/templates/profiles_v2.json`)

| Profile | Gateway alias | Cap | 17A analogue |
|---|---|---|---|
| P1 native non-thinking | lingsante-native | 32 | arm A, cap 8 |
| P2 controlled reasoning 256 | lingsante-r256 | 289 | arm B, cap 289 |
| P3 controlled reasoning 1024 | lingsante-r1024 | 1057 | arm C, cap 1057 |
| P4 native thinking | lingsante-thinking | 4096 | arm D, cap 2048 |
| C2 matched control | lingsante-thinking | 289 | none |
| C3 matched control | lingsante-thinking | 1057 | none |

P2/P3 have `instruction: reasoning`; the other profiles use `answer_only`. Because reasoning counts toward the
cap, C2/C3 give native thinking exactly the same total token allocation as P2/P3. Every request uses seed 42,
temperature 0 and top_p 1. `freeze` rejects any profile that the configured backend would refuse.

## Execution and failure policy (prespecified in the manifest)

The scheduler sends one request at a time, keeps at least 0.35 s between requests, appends every result to an
fsync'd checkpoint, and resumes from it.

**Stop immediately and record nothing** (the run resumes later) when:
- the STOP file is present;
- the budget is exhausted;
- `guard.sh` reports busy;
- the gateway reports busy (429), quota exhausted (429), auth or config errors (400/401/408/413/415), or operator review (503);
- the gateway returns 504, because the engine may still be generating;
- a transport error is still failing after 2 retries (5 s, then 30 s).

**Retry:** 429 "Request rate exceeded" is retried.

**Record as missing:** a 502 is recorded as `missing` without a retry. A missing item counts as incorrect in the
primary intention-to-treat (ITT) analysis.

## Scoring and statistics

- **Primary metric:** ITT accuracy. Truncated, missing and unparseable answers all count as incorrect.
- **Parsers:** the conservative parser is primary; strict and exploratory are sensitivity analyses.
- **Further sensitivity analyses:** complete-case accuracy, and "parsed answer correct regardless of truncation"
  (`accuracy_primary_incl_truncated`, which is 17A's `correct` definition).
- **Intervals:** Wilson and percentile-bootstrap 95% CIs (B=10,000, seed 20261129).
- **Paired comparisons:** exact McNemar and a paired bootstrap of the difference.
- **Multiple comparisons:** Holm within each benchmark over P2/P3/P4 vs P1, P2 vs C2 and P3 vs C3.
- **PubMedQA only:** macro-F1, balanced accuracy, per-class sensitivity and the confusion matrix.

## Differences from MedMCQA 17A (deliberate or unresolved)

1. **Execution path.** 17A called the engine directly on `:8080` (`benchmarks/medmcqa/run_medmcqa_17a.py:26`) and
   read controller telemetry from the server log. 18A/18B go through the gateway, which does not expose that
   telemetry. A direct-engine adapter exists but refuses to start unless `owner_authorized_direct_engine: true`.
2. **Option order.** 17A randomized it ([limitations](limitations.md)). 18A/18B use the official order for the
   principal comparison.
3. **Prompt and parser regexes.** 17A loaded these from frozen `protocol.json` (`run_medmcqa_17a.py:276-292`),
   which is not in the repo, so its parsers cannot be reproduced here.
4. **Truncation.** 17A counted a parsed answer as correct even when truncated (`:613-615`); here truncation counts
   as incorrect in the primary analysis. 17A's rule is reported as a sensitivity analysis.
5. **Caps.** P1 is 32 vs 8 in 17A, and P4 is 4096 vs 2048. Both are owner decisions.

## Open questions (not guessed)

- Model Zoo root path on the Mac Studio.
- Final gateway `--max-completion` setting.
- Credential sizing: a 200-item × 6-profile run is 1,200 requests and 1,364,000 allocated completion tokens per
  benchmark. That exceeds the default credential (1,000 requests / 2M tokens) for 18A+18B together.
- HospitalBench runner identity and process signature (see [HospitalBench README](../benchmarks/hospitalbench/README.md)).
- Whether 502 rejections should be retried.
- The chat template text.
- Whether to use the direct-engine path so controller compliance can be observed.
