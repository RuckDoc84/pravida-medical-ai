# Rights review and transfer plan — owner approval required

## Rights and notices

The pinned upstream `inclusionAI/LingSante-3.1-flash-MXFP4` model card at `56229393c30374608ce101f14fa2483b51c2229c` declares MIT; the pinned API lists the revision as public and ungated. Local source config and weight-index digests match conversion provenance and the pinned repository: the config matches the Git blob; the index matches the LFS payload SHA-256 (not the Git pointer ID). Local download metadata for these files and the README points to the same revision.[1] MIT ordinarily permits modification, derivative distribution and commercial use, subject to retaining the required copyright and permission notice.[4] No separate `LICENSE` was found in the pinned tree; the direct URL returned 404, and the card does not supply a model-specific copyright notice. The card discourages autonomous clinical use and calls for qualified review and privacy protection.[1] Do not infer separate medical-device authorization, broader rights in underlying assets, or a blanket right to redistribute metadata and weights without the correct notice. No additional upstream approval or gating requirement was found in the pinned material; confirm the canonical notice, any additional applicable terms and redistribution authority with the rights holder or counsel. **Hold all weight uploads, including private uploads. Conversion-only is the fallback.**

MLX and the frozen MLX-LM source provide MIT license text. Carry applicable notices for source and any vendored code separately.[5][6] The MedMCQA source repository supplies an MIT code license; that alone is not clearance of source question rights. Share aggregate results only until those rights are resolved.[7] No blanket project license has been applied; Apache 2.0 is recommended for original Pravida engineering only, pending owner approval and third-party review. MedQA, PubMedQA and HospitalBench data are not included and need separate, revision-specific reviews before any redistribution.

## Material and sizing

Local verification reconciled the headers, named tensor keys, offset ranges, file sizes, conversion manifest and index for all 277 shards (323,594,561,600 bytes, ~301.37 GiB). The local upload manifest carries archived full-file digests plus the newly measured header digests; it is not a newly rehashed 323.6 GB payload. Do a full payload rehash against the conversion manifest in a separate maintenance window before transferring. It will read the entire checkpoint; do not run it concurrently with model benchmarks. Do not create a second copy of the model.

Transfer-only lower bounds for sustained usable uplink: 28.76 h at 25 Mb/s, 14.38 h at 50 Mb/s, 7.19 h at 100 Mb/s, 2.88 h at 250 Mb/s, or 1.44 h at 500 Mb/s. Actual throughput has not been measured; hashing, service overhead and interruptions lengthen elapsed time. Free Hugging Face private storage is documented as 100 GB, so this upload needs verified organization capacity or an owner-approved storage decision; account headroom, quota and billing authority are not verified.[2]

## Once explicitly approved

1. Verify the authenticated organization, quota, billing and private target; create or reuse only the owner-approved private model repository, and read back its exact visibility. Keep the evaluation repository separate, aggregate-only.
2. Stage reviewed model card, canonical upstream notice and metadata independently. Hash every approved local file; use the exact relative-file allow-list from the local upload manifest, not a broad folder copy. Exclude `engineering/`, caches, internal manifests and all unrelated material.
3. Use `hf upload <verified-org>/<verified-model-repo> "$PRAVIDA_MODEL_DIR" . --repo-type model --private` with one `--include <exact-filename>` per allowed file or the equivalent `HfApi.upload_folder(..., allow_patterns=...)`. Use a separate upload-only environment with `huggingface_hub` and `hf_xet`. Both the installed 2.4.0 guide and current guide describe resumable Xet upload by retrying the same target and allow-list; do not use the obsolete `upload-large-folder` CLI command on this version.[3]
4. Pin the resulting remote commit and query its tree for every expected entry, size and available full-file SHA-256. Do not equate an Xet identifier, etag or Git blob ID to SHA-256 by assumption. Mark absent hashes as not remotely proven without downloading/re-hashing. Record visibility, quota used and the remote revision. Pause and escalate any failed check.

## Sources

[1] https://huggingface.co/inclusionAI/LingSante-3.1-flash-MXFP4/blob/56229393c30374608ce101f14fa2483b51c2229c/README.md
[2] https://huggingface.co/docs/hub/storage-limits
[3] https://huggingface.co/docs/huggingface_hub/guides/upload
[4] https://opensource.org/license/mit
[5] https://raw.githubusercontent.com/ml-explore/mlx-lm/1bf8da05a1ef30a3eb2e8a634180be6557fd3ca0/LICENSE
[6] https://raw.githubusercontent.com/ml-explore/mlx/main/LICENSE
[7] https://github.com/medmcqa/medmcqa/blob/main/LICENSE.md
