# Experiment 18B — PubMedQA (PQA-L, yes/no/maybe)

**Draft protocol. Nothing in this directory has been run on the model.** Files:

- [`pubmedqa_official_test_pmids.txt`](pubmedqa_official_test_pmids.txt): the 500 official test PMIDs, taken from
  `data/test_ground_truth.json` in pubmedqa/pubmedqa at a pinned commit. IDs only.
- [`exp18B_pubmedqa_cohorts.json`](exp18B_pubmedqa_cohorts.json): 20 dev items from the non-test half and 200 test
  items from the official 500. Both are stratified by label (aggregate counts only: test yes 110 / no 68 /
  maybe 22).
- [`EXP18B_protocol_v1_draft.json`](EXP18B_protocol_v1_draft.json): hash-pinned protocol draft.

Prompts contain only the question and the abstract context sections. The abstract conclusion (`LONG_ANSWER`) and
the labels are never sent, and the audit checks this. This repository contains no abstracts, questions or labels.
See [DATASETS](../datasets/DATASETS.md) and the [evaluation framework](../../docs/evaluation-framework.md).
