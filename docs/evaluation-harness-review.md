# Harness review (Phase 2 prerequisite) — 2026-11-29

Method: shallow clones of each repository at the commit listed, **reading source only** (nothing executed, no
packages installed). Every statement below is from the cited file at that commit unless marked *unverified*.

| Harness | Commit read | License |
|---|---|---|
| EleutherAI lm-evaluation-harness | `d6de81643928` (2026-09-14) | MIT |
| UK AISI Inspect AI / inspect_evals | `32f7dfe48b89` / `4ac793725d7d` (2026-11-28 / 11-25) | MIT / MIT |
| HuggingFace LightEval | `b97a6533bec2` (2026-10-29) | MIT |
| Stanford HELM (incl. MedHELM) | `63754d05db6f` (2026-06-05) | Apache-2.0 |
| OpenAI simple-evals (HealthBench) | `652c89d0ca9d` (2026-04-22) | MIT |
| ml-explore mlx-lm (server, evaluate) | `6fe0ce48c90c` (2026-11-24) | MIT |
| llama.cpp `tools/server/README.md` | master as fetched 2026-11-29 | MIT (repo) |

## Per-harness findings

### lm-evaluation-harness (`lm_eval/tasks/medqa`, `lm_eval/tasks/pubmedqa`)
- **MedQA** `medqa_4options`: dataset `GBaker/MedQA-USMLE-4-options-hf` (a *different* HF repo from the one in the
  directive; has train/dev/test JSON; not hash-checked against the original here). `output_type: multiple_choice` =
  **log-likelihood** ranking of the strings `A/B/C/D` after `Question: …\nA. …\nAnswer:`; metrics `acc`, `acc_norm`;
  zero-shot unless `--num_fewshot`.
- `medqa_4options_cot`: generation, `do_sample: false, temperature: 0.0, max_gen_toks: 512`; extraction regex
  `Final Answer:\s*(?:\*\*)?\s*([A-D])`, `take_first`; metric exact_match.
- **PubMedQA**: `bigbio/pubmed_qa`, config `pubmed_qa_labeled_fold0_source`, `test` split, log-likelihood over
  `yes/no/maybe` after `Abstract: …\nQuestion: …\nAnswer:`; metric `acc` only (no macro-F1). I downloaded that repo's
  `pqal.zip` (sha256 `c9d448dc…`) and confirmed its `pqal_test_set.json` has exactly the 500 official PMIDs with
  identical labels. Loading goes through a **dataset loading script** (`pubmed_qa.py`), which is remote code.
- Seeds: CLI `--seed` default `0,1234,1234,1234`.
- Local server: `local-chat-completions` raises for log-likelihood ("Loglikelihood … is not supported for chat
  completions…"). Log-likelihood tasks need `local-completions` with prompt logprobs; whether mlx_lm.server returns
  *prompt* (echo) logprobs is *unverified*. mlx-lm also ships `mlx_lm.evaluate`, an in-process lm-eval adapter
  (loads the model itself, so a second resident copy of the weights).

### Inspect AI / inspect_evals
- **MedQA** (`inspect_evals/medqa/medqa.py`): `bigbio/med_qa` @ `ddef95d2…`, subset `med_qa_en_bigbio_qa`, split test.
  At bigbio revision `484a6c06…` I measured this subset as **5 options for all 1,273 test items**, so Inspect's MedQA
  is the 5-option variant, not the 4-option benchmark the directive specifies. Uses a vendored builder script.
- **PubMedQA**: `qiaojin/PubMedQA` @ `9001f285…` (same revision as ours), filtered to a bundled copy of
  `test_ground_truth.json` → 500 items. Options shown as letters A/B/C mapped to yes/no/maybe; abstract sections joined
  without labels; `long_answer` kept only in metadata (not in prompt).
- Prompting: generation with template `ANSWER: $LETTER`; `parse_answers` tries a strict last-line `ANSWER:` pattern,
  then a lenient fallback; scorer `choice()`. Choice shuffling is opt-in at dataset load.
- Determinism: `GenerateConfig.seed` documented as "OpenAI, Google, Mistral, Groq, HuggingFace, and vLLM only".
- Local servers: providers include `openai_compatible`, `llama_cpp_python`, `vllm`, `ollama`, `hf`, `mockllm`.
  Structured eval logs are a strength for traceability.

### LightEval
- `med_qa` (`tasks/tasks/med.py`): `bigbio/med_qa` subset `med_qa_en_source` (I measured **5 options**) but the
  prompt says "Give a letter answer among A, B, C or D" — prompt/option mismatch; evaluates `validation` **and** `test`;
  `generation_size=5`, exact_match, stop `\n`.
- `pubmedqa` (`tasks/tasks/pubmedqa.py`): `pqa_labeled`, `evaluation_splits=["train"]` = **all 1,000 PQA-L items**
  (the directive forbids this); query embeds raw `CONTEXTS`; `choices=[gold]` only; exact_match on 1 generated token.
- Conclusion: not usable as-is for either benchmark under this protocol.

### HELM / MedHELM
- MedQA scenario downloads the same Google Drive archive, uses `US/4_options/phrases_no_exclude_{split}.jsonl`, and
  strips trailing `"` from options (cites jind11/MedQA issue #5). Classic spec: `ADAPT_MULTIPLE_CHOICE_JOINT`, default
  `max_train_instances=5` (5-shot), `max_tokens=5`, `temperature=0.0`.
- PubMedQA scenario: docstring says splits follow the official script, but the code at this commit downloads
  `ori_pqal.json` (all 1,000 items) into `test_set.json` and emits every item as `test`, i.e. a **1,000-item test set**
  (contrary to the directive). MedHELM spec: zero-shot, "Answer A for yes, B for no or C for maybe…".
- Clients include `openai_client.py`, `vllm_client.py`; pointing them at a local MLX/llama.cpp server is *unverified*.

### OpenAI simple-evals / HealthBench
- No MedQA/PubMedQA. `healthbench_eval.py` scores with an **LLM grader** (`GRADER_TEMPLATE`, `grader_model`) over
  rubrics — not allowed as primary scoring here. Candidate *secondary* clinical-behaviour eval later.

### Serving options on Apple Silicon
- **mlx_lm.server**: routes `/v1/completions`, `/v1/chat/completions`; accepts `max_completion_tokens` (falls back to
  `max_tokens`), `seed`, `logprobs`, `top_logprobs` (≤11), `chat_template_kwargs` (thinking switch for templates that
  support it). `SERVER.md`: "not recommended for production as it only implements basic security checks."
- **llama.cpp llama-server**: `--seed` default −1 (random); per-request `seed`; `cache_prompt` default true and the
  README says it "can cause nondeterministic results"; `--reasoning-budget N` and `--reasoning-format` are **server
  flags**, so thinking budgets can't be varied per request.
- **v0.2 gateway** (Pravida-internal): not inspected — its thinking/controller fields and completion caps must be
  verified before freezing (directive Phase 3).

## Recommendation: build a thin deterministic core, keep harnesses as cross-checks

No reviewed harness meets the protocol as-is. They differ on the 4-vs-5-option MedQA variant, on PubMedQA's test
definition (500 vs 1,000), log-likelihood vs generation, and parsing. None ships the four-profile reasoning-budget
design, ITT missing/truncation policies, McNemar/paired-bootstrap/Holm, or production-endpoint guards.

- **Build** (done here, small and stdlib-only): data verification and normalization, frozen manifests, prompts,
  parsers, scheduler, statistics, audit. Scoring code we fully control is easiest to audit and keep deterministic.
- **Wrap/align later**: (1) an **Inspect AI** export of our frozen items, prompts and parsers, for log tooling and
  outside reproducibility (Inspect's PubMedQA already uses the official 500 IDs and the same HF revision); (2) an
  **lm-eval `medqa_4options` / `pubmedqa`** log-likelihood run as a *separate*, non-comparable protocol for continuity
  with published numbers, if the backend can return prompt logprobs.
- **Do not adopt** LightEval's MedQA/PubMedQA tasks or HELM's current PubMedQA scenario for this protocol.
- Serving: an OpenAI-compatible adapter covers mlx_lm.server, llama-server and (pending verification) the v0.2
  gateway. All three are implemented behind loopback-only allow/deny lists.
