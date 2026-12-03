# Experiment 18A — MedQA (USMLE, English, 4 options)

**Draft protocol. Nothing in this directory has been run on the model.** Files:

- [`exp18A_medqa_cohorts.json`](exp18A_medqa_cohorts.json): frozen cohort ID lists. 20 dev items from the
  official dev split, stratified step1 11 / step2&3 9. 200 test items from the official test split, stratified
  step1 107 / step2&3 93. Each list has its seed and its sha256.
- [`EXP18A_protocol_v1_draft.json`](EXP18A_protocol_v1_draft.json): pins the data hashes, cohorts, template,
  profiles, parser and statistics plan by sha256. It also lists the owner decisions that are still open.

**Licence:** MedQA licence statements conflict (MIT in the GitHub repo, CC-BY-4.0 on one HF mirror, "unknown" on
another), and the questions derive from exam-prep material. This public repository therefore holds **only IDs and
hashes**. No question text, options, answers or per-item model outputs are stored here. See
[DATASETS](../datasets/DATASETS.md).

How to run: [Mac Studio guide](../mac_studio/RUN_ON_MAC_STUDIO.md). Method:
[evaluation framework](../../docs/evaluation-framework.md).
