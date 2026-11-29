# Release claims and study limitations

The Pravida conversion uses the upstream inclusionAI checkpoint. The approximately 563.95B logical parameters are not all activated for each token; the upstream card reports approximately 25B active. The representation keeps routed expert weights in native MLX MXFP4 and converts applicable FP8 tensors to BF16. This is not a uniform four-bit model. The model has 72 layers, 512 routed experts, eight selected per token, and hybrid KDA/MLA attention. This conversion omits multi-token prediction layers and does not reproduce all original FP8 activation computation. No NVIDIA numerical equivalence or reproduction of upstream benchmark scores is claimed.

## Prospective MedMCQA experiment 17A

200 development-disjoint questions, four profiles, 800 sequential requests, frozen cohort and execution protocol, temperature 0, seed 42, randomized answer order, conservative primary parser. The prespecified primary comparison was controlled R256 versus rapid native nonthinking; R256 versus native thinking was a Holm-adjusted secondary comparison. Comparisons were paired by question. Scores refer to the experimental total completion caps shown, not the gateway's general defaults.

| Profile | Conservative accuracy | Completion cap | Mean latency | Mean completion tokens |
| --- | ---: | ---: | ---: | ---: |
| Native nonthinking | 37.0% | 8 | 1.53 s | 5.61 |
| Controlled R256 | 83.0% | 289 | 16.04 s | 209.35 |
| Controlled R1024 | 86.5% | 1,057 | 42.98 s | 594.33 |
| Native thinking | 65.5% | 2,048 | 69.71 s | 966.10 |

R256 versus native thinking: +17.5 percentage points (paired-bootstrap 95% CI +12 to +23; Holm-adjusted p ≈ 1.11×10⁻⁹), 4.35× lower mean latency, 78.3% fewer completion tokens, and approximately 5.5× as many correct answers per summed inference hour. R1024 versus R256: +3.5 points, not statistically significant in this cohort.

**Interpretation:** Exploratory opening-answer scoring put native nonthinking at 75%, compared with 37% under the conservative parser; output formatting and completion limits materially affected the primary endpoint. Total completion caps differed across profiles. These data do not isolate the causal effect of reasoning control. This is one model and one workstation, with 55 dental questions in a sample of 200. Training-data contamination is not excluded. There is no independent replication, matched NVIDIA comparison, prospective patient-outcome study, or demonstration of autonomous clinical safety.

Research only. No patient records, raw benchmark questions, prompts or responses are in the intended release. The results do not validate patient-facing use. Formal verification, if later undertaken, would verify the specified software rules, not the underlying medical evidence.
