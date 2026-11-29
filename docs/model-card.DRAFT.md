# Model card draft — LingSante-3.1-flash-MLX-MXFP4-BF16

**Draft; no public repository or weights are available through Pravida.** Converted by Pravida Health; not independently trained. Source: `inclusionAI/LingSante-3.1-flash-MXFP4`, pinned to `56229393c30374608ce101f14fa2483b51c2229c`.[1]

## Representation and conversion

Approximately 563.95B logical parameters and approximately 25B active (upstream estimate). The model has 72 transformer layers, 512 routed experts (eight per token) and hybrid KDA/MLA attention. The conversion retains native MLX MXFP4 routed expert weights and converts applicable FP8 tensors to BF16. It omits current multi-token prediction layers and does not fully reproduce the upstream FP8 activation path. It is not a uniform four-bit quantization and has not been shown numerically equivalent to an NVIDIA reference.

Storage: 277 Safetensors shards total 323,594,561,600 bytes on disk (about 301.37 GiB). Tested workstation: Apple Silicon Mac Studio, 512 GiB unified memory. Testing on lower-memory systems has not been established. Budget additional memory for KV cache, peak prefill and OS use. Tested Python 3.12.16, MLX 0.32.4, and MLX-LM `0.32.3.dev21+g1bf8da05a` at `1bf8da05a1ef30a3eb2e8a634180be6557fd3ca0`.

## Reproduction and inference

Use the pinned native checkpoint and the separate conversion and frozen-engine reproduction instructions. Use trusted local files, offline tokenization, and the loopback launcher. Install the gateway from a separate 3.12 environment. The engineering repository link is withheld until the owner approves a public repository and the URL has been verified. The gateway provides native nonthinking, controlled 256, controlled 1,024, and native thinking profiles with a bounded, nonstreaming API. The engineering README describes loading, sampling, caps, and the local-only client contract.

## Evaluation

MedMCQA 17A used 200 development-disjoint, answer-order-randomized questions across four profiles. Conservative accuracies were 37.0%, 83.0%, 86.5%, and 65.5%, respectively; the 37.0% profile was 75% with an exploratory opening-answer parser. The profiles used unequal completion caps; results cannot isolate reasoning control. See `limitations.md` for methodology, latency and token use. No test with patients or matched NVIDIA reference; contamination and external reproducibility have not been established. Likely failure modes include answer format and truncation, incorrect clinical claims, omissions and unsupported evidence attribution.

## Intended use and rights

Research evaluation only. No autonomous diagnosis, treatment, prescribing or triage. No PHI or confidential source material. The pinned upstream card declares MIT and provides responsible-use guidance; retained notices and finalized rights review are prerequisites to any model distribution.[1][4]

## Sources

[1] https://huggingface.co/inclusionAI/LingSante-3.1-flash-MXFP4/blob/56229393c30374608ce101f14fa2483b51c2229c/README.md
[4] https://opensource.org/license/mit
