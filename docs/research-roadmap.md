# Contribution issues — private staging drafts

These are drafts, not filed GitHub issues. For each issue, publish objective, status, source, method and acceptance criteria, retaining the limitation. Do not add externally supplied information without permission.

| Issue | Status and source | Proposed method and acceptance | Limitation |
|---|---|---|---|
| Replicate HospitalBench independently | Blocked on runner identity; `benchmarks/hospitalbench/` | Pin commit; mock smoke, then report coverage, errors, tokens and timings on a serial run. | No access or data rights yet. |
| Evaluate MedQA | Not started; `benchmarks/medmcqa/` as pattern | Prespecify dataset/split, parser and caps; report accuracy and uncertainty per arm. | Contamination and split/license review. |
| Evaluate PubMedQA | Not started; `benchmarks/medmcqa/` as pattern | Pin split and label parser, test prompt formatting and matched caps; release aggregate results. | Access rights and unverified clinical transfer. |
| Match NVIDIA and Apple Silicon | Not started; `conversion/`, `inference/` | Lock revisions, seeds, prompts and evaluation settings; separate numerical and task-level parity and report discrepancies. | FP8 paths differ. |
| Independently review gateway security | Local only; `gateway_security.py`, `THREAT_MODEL.md` | Review boundaries and run a separately controlled mock and intended-proxy suite; resolve high-severity findings. | No certification or live attack testing. |
| Reproduce conversion offsite | Portable pilot staged; `conversion/` | Start from pinned metadata, validate all shard/index checks and compare independent smoke results. | Requires suitable hardware and input rights. |
| Adapt reasoning budgets per item | Not started; `inference/reasoning_budget.py` | Evaluate a preregistered policy against fixed budgets at matched total tokens; report paired intervals and tail latency. | Avoid tuning on the held-out set. |
| Reproduce FP8 activations natively | Incomplete; `conversion/` | Validate per-op tolerances on small reference tensors, then compare outputs under a pinned reference. | Current release not numerically equivalent. |
| Restore multi-token prediction | Omitted; `conversion/`, `inference/` | Validate independent loaded layer parity and exact greedy behavior where appropriate; measure overhead. | No demonstrated speedup. |
| Optimize hybrid KDA/MLA caches | Not started for release; `inference/` | Run deterministic cached/uncached replays and report errors, memory, and latency. | No cross-request cache in frozen engine. |
| Validate long context | Short smoke only; `gateway_tokenizer.py` | Sweep prefix lengths with held-out evidence fixtures and report error/latency/memory curves. | Context fit does not prove recall. |
| Validate concurrent inference/batching | One active request validated; `benchmark_gateway_v02.py` | Use separate staging; verify quota and backend drain, then benchmark fairness and isolation. | Do not enable in frozen deployment. |
| Study additional quantization | Not started; `conversion/` | Match datasets and budgets; report accuracy drop, footprint and confidence intervals. | One checkpoint is not general evidence. |
| Distribute across Apple Silicon | Not started; `inference/` | Reproduce sharding on two machines and measure communication and outputs. | Device/network dependence. |
| Support CUDA and ROCm | Not started; `inference/`, `conversion/` | Use shared adapter contract and correctness fixtures before benchmarking both backends. | No current compatibility claim. |
| Add deterministic statistics tools | Not started; `benchmarks/medmcqa/` | Validate interval, missingness and multiple-comparison routines against independent implementations. | Do not delegate clinical decisions. |
| Retrieve evidence with provenance | Not started; `docs/research-roadmap.md` | Use pinned evidence; check citation precision, timestamps and evidence-response traceability. | Sources may be incomplete/outdated. |
| Calibrate clinical uncertainty | Not started; `docs/research-roadmap.md` | Test abstention and calibration on held-out cohorts with prespecified metrics. | Dataset shift; no patient exposure. |
| Detect medical hallucinations | Not started; `docs/research-roadmap.md` | Use blinded adjudication; report unsupported-claim detection, misses and reviewer agreement. | Annotation uncertainty. |
| Formalize specified rules in Lean 4 | Not started; `docs/research-roadmap.md` | Prove a small explicit rule set and test boundary rules against human-reviewed fixtures. | Proof is not evidence validity. |
| Integrate multiomics | Not started; `docs/research-roadmap.md` | Define provenance schema and synthetic pilot; verify exclusion of identifiers and validate with approved datasets only. | Consent and cohort review required. |
| Evaluate functional phenotyping | Not started; `docs/research-roadmap.md` | Prespecify phenotypes, adjudication and independent reproducibility criteria. | No inference from synthetic success to clinical utility. |
| Prospectively evaluate physician-augmented workflows | Not started; `docs/research-roadmap.md` | Obtain appropriate oversight; prespecify endpoints and safety monitoring before enrollment. | Requires ethics and privacy review; no autonomous use. |
