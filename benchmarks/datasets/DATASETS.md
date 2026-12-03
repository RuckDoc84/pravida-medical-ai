# Datasets — provenance and verification (Phase 1)

Machine-readable record: [`data_manifest.json`](data_manifest.json) (hashes for every source and normalized file, plus all
checks). Produced by [`acquire_and_verify.py`](acquire_and_verify.py), a deterministic stdlib parser that never runs code from
downloads. The `pyarrow` cross-checks are optional. Acquired 2026-11-29 on the Linux build box; the manifest was regenerated 2026-11-30 after the scripts moved into this repository (normalized-file hashes unchanged, only generator path/hashes differ). The Mac Studio
re-acquires with [`acquire_data.sh`](../mac_studio/acquire_data.sh) and must reproduce the same normalized hashes
(`tests/test_eval_repo_files.py`, `RealDataTests`).

## Verification summary (all measured)

| Dataset / split | Rows | Published | Match | Label distribution |
|---|---|---|---|---|
| MedQA US 4-opt train | 10,178 | 10,178 | ✅ | A 2584 / B 2654 / C 2557 / D 2383 |
| MedQA US 4-opt dev | 1,272 | 1,272 | ✅ | A 330 / B 316 / C 352 / D 274 |
| MedQA US 4-opt test | 1,273 | 1,273 | ✅ | A 353 / B 309 / C 346 / D 265 |
| MedQA US 5-opt train/dev/test | 10,178 / 1,272 / 1,273 | same | ✅ | test: A 273 / B 277 / C 252 / D 269 / E 202 |
| PubMedQA PQA-L (all) | 1,000 | 1,000 | ✅ | yes 552 / no 338 / maybe 110 |
| PubMedQA official test | 500 | 500 | ✅ | yes 276 / no 169 / maybe 55 |
| PubMedQA CV pool (non-test PQA-L) | 500 | — | — | yes 276 / no 169 / maybe 55 |
| PQA-A (HF, metadata check only) | 211,269 | — | — | yes 196,144 / no 15,125 |
| PQA-U (HF, metadata check only) | 61,249 | — | — | unlabeled |

MedQA test `meta_info`: step1 679 / step2&3 594. Dev: 701 / 571.

## Sources and pins

**MedQA (USMLE, English)**
- Original: archive on Google Drive linked from <https://github.com/jind11/MedQA> README (file id
  `1ImYUSLk9JbgHXOemfvyiDiirluZHPeQw`). `medqa_data.zip` sha256
  `1c2ca8130b3d86d9a99a432ab9bef14f3bb9807bef20facd9ac86ba36960f629` (131,741,885 bytes). Repo commit
  `27b02f66aac217933c9648a06f82e9f720377925`.
  - 4-opt test `US/4_options/phrases_no_exclude_test.jsonl` sha256 `c3b905cc…a2beb`; dev `774bbd90…581d9`;
    train `3a65baf7…dd790324` (full hashes in the manifest).
- HF `GBaker/MedQA-USMLE-4-options` @ `0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18`: train and test files are
  **byte-identical** to the original 4-option files (same sha256). **This repo has no dev split.** The dev split
  comes from the original archive.
- HF `bigbio/med_qa` @ `484a6c066fe8e75c83edea0c88b5169316714fcd`: `med_qa_en_4options_source` and
  `med_qa_en_source`, train/validation/test, are content-identical and in the same order as the original files.
- The 4-opt and 5-opt files align line by line: same question and the same correct-answer text on every line of
  every split.

**PubMedQA**
- Original: <https://github.com/pubmedqa/pubmedqa> @ `1cbae8e92f72f20c8d3747cbb3bf5bc53554d997`:
  `data/ori_pqal.json` (1,000 PQA-L) and `data/test_ground_truth.json` (**the official 500 test PMIDs → labels**).
  `preprocess/split_dataset.py` (read, not run) produces the 500/500 test/CV split with `random.seed(0)`. We use
  the published `test_ground_truth.json` IDs directly and don't regenerate them.
- Frozen official test ID list: [`pubmedqa_official_test_pmids.txt`](../pubmedqa/pubmedqa_official_test_pmids.txt) (500 PMIDs in ascending numeric order,
  file sha256 `ab8c63296777baf4541400daa675b12346745cc306ccaa43336dae7bbb9aa6e4`).
- HF `qiaojin/PubMedQA` @ `9001f2853fb87cab8d220904e0de81ac6973b318`: `pqa_labeled` has the same 1,000 PMIDs and
  **0 content differences** from GitHub (question, contexts, long answer, label). HF exposes PQA-L as one `train`
  split, so the official test IDs have to be applied separately. PQA-A and PQA-U share no PMIDs with PQA-L.
- Cross-check: `bigbio/pubmed_qa` `pqal.zip` (used by lm-eval) contains a `pqal_test_set.json` that matches the
  500 official PMIDs and labels exactly.

## Licenses and terms (as stated by each source; not legal advice)
This repository is public. Consistent with [license-and-upload](../../docs/license-and-upload.md), it contains no MedQA or PubMedQA item text, options, contexts, conclusions or gold labels: only IDs, file hashes, counts and (after review) aggregates.

- jind11/MedQA: MIT License file ("Copyright (c) 2022 Di Jin"). GBaker HF card: `cc-by-4.0`. bigbio card:
  `license: unknown`. **These statements conflict.** The questions come from medical-exam preparation material,
  so redistribution rights to the underlying text are unclear. Policy: do not republish MedQA item text. Publish only
  IDs, hashes and aggregate results.
- PubMedQA: MIT License file ("Copyright (c) 2019 pubmedqa"), HF card `mit`. Contexts are PubMed abstracts. Same
  policy: publish IDs and aggregates only.

## Normalized schema (`<benchmark_dir>/normalized/`)
- `*.items.jsonl` is what the model can see. Fields: `id, benchmark, variant, split, question, options` (MedQA
  letters in official order; PubMedQA `yes/no/maybe`), `context` (PubMedQA list of `{label,text}` sections, **no
  conclusion**), `source` (file + line index, or PMID), `meta` (MedQA `meta_info`; PubMedQA year/MeSH, never put in
  prompts), `content_sha256`.
- `*.answers.jsonl` holds the gold labels: `{id, answer[, answer_text]}`. Only the scorer reads it. The runner
  never loads it.
- **Excluded entirely:** PubMedQA `LONG_ANSWER` (abstract conclusion) and `reasoning_required_pred` /
  `reasoning_free_pred`. The loader rejects any items file that contains gold/conclusion keys, and the audit checks
  that no prompt contains the conclusion text.
- IDs: `medqa-us4-{split}-{line:05d}`, `medqa-us5-…`, `pubmedqa-{PMID}`. PubMedQA splits are `test` (official 500)
  and `cv_pool` (the other 500).
- Converter `pravida_eval/datasets/convert.py` v1.0.0. Script and converter hashes are recorded in the manifest.
  A test confirms that running it twice gives byte-identical output.

## Known issues and caveats (measured unless cited)
1. **Options with trailing whitespace or a stray `"`** (4-opt): train 533, dev 65, test 56 options. HELM documents
   the same problem (jind11/MedQA issue #5). We keep the stored text verbatim and only trim whitespace when
   rendering prompts.
2. **Items that refer to absent context** ("Please refer to the summary above…"): 4-opt train 15, dev 2, test 3.
   None of these are in the frozen 18A dev or test cohorts. They are kept in the dataset for fidelity.
3. **Duplicate question texts**: 2 inside 4-opt train. 0 in dev/test. No exact question-text overlap between
   train/dev/test. PubMedQA: 0 duplicate PMIDs or questions in PQA-L.
4. **4-option construction**: the 4-option variant was built by the dataset authors by deleting one wrong option
   at random (Jin et al., quoted in HELM's `med_qa_scenario.py`). Scores on 4-opt and 5-opt are **not comparable**.
5. `US_qbank.jsonl` has 14,369 rows, while the published splits total 12,723. The difference is not explained in
   the files we read. We use only the official split files.
6. HF `qiaojin/PubMedQA` stores `reasoning_required_pred`/`reasoning_free_pred` as character arrays
   (`['y','e','s']`). This is a formatting quirk. We don't use these fields.
7. **Contamination**: both benchmarks have been public since 2019–2020 and are widely mirrored. LingSante's
   training data is unknown to us, so contamination **cannot be ruled out or measured here**. Treat absolute scores
   with caution. Ask the model owner for any decontamination notes.
8. Other harnesses don't agree on what "MedQA" and "PubMedQA test" mean. See [the harness review](../../docs/evaluation-harness-review.md). Published
   numbers from other protocols are not directly comparable.
