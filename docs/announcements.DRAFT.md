# Public announcement drafts — do not post automatically

## X

Pravida Health ran the ~564B-parameter LingSante model on one 512 GB Apple Silicon workstation using MLX. In one 200-question MedMCQA study, controlled reasoning improved strict scores vs. native thinking and used fewer tokens. Unequal budgets; not clinical validation.

Follow-up: R256 scored 83.0% vs. native thinking at 65.5% under our conservative parser (16.04 s vs. 69.71 s mean latency). Answer formatting mattered: native nonthinking was 37% on the strict parser, 75% on an exploratory parser. We’re preparing replication materials.

## LinkedIn

Pravida Health converted and ran inclusionAI’s approximately 564B-parameter LingSante model using MLX on a single 512 GB Apple Silicon workstation. Our conversion uses native MLX MXFP4 for expert weights and BF16 for applicable FP8 tensors. It is not a uniform four-bit conversion and does not reproduce the original FP8 activation path in full.

In a prospective, 200-question MedMCQA experiment, our controlled 256-token reasoning profile scored 83.0% under a conservative parser, versus 65.5% for native thinking. Mean latency was 16.04 vs. 69.71 seconds, and mean completion tokens were 209.35 vs. 966.10. The total completion budgets differed. The native nonthinking result was also sensitive to scoring: 37% under the conservative parser and 75% under an exploratory opening-answer parser.

This was a one-model, one-workstation study, with dental questions making up 55 of 200 items. Training-data contamination has not been excluded. These findings are not clinical validation. We are preparing the conversion tools, reasoning controller, evaluation methods and benchmark gateway so others can independently replicate the work.

Do not add repository links or claims of availability until the intended repositories are public and verified.
