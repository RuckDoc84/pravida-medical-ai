# Reproduction plan

## Gateway and frozen inference

The gateway is a separate Python 3.12 process. See the [gateway README](../README.md) for its locked installation and mock acceptance. The `inference/` launcher copies are **portable derivatives** of the local frozen launcher, not byte-identical replacements. The reasoning controller is byte-identical; only the launcher path setup, the offline ready-report destination, and the corresponding base dependency digest were changed. Never overwrite the local frozen archive with these copies.

On a separate eligible Apple Silicon workstation, configure `PRAVIDA_MODEL_DIR` to a verified converted checkpoint and `PRAVIDA_READY_FILE` to a new filename in a private, writable local directory. Install the pinned inference requirements in their own Python 3.12.16 environment. Use `inference/pravida_medical_server_v03.py --preflight` before enabling inference. Only on an idle, authorized system, start the same script without `--preflight` and retain the local-only listener. Use the separate gateway to select a profile. Neither `--preflight` nor mock testing requires loading weights.

## Conversion only (no weight redistribution)

A capable workstation and two distinct source/destination directories are required. Obtain the pinned upstream MXFP4 checkpoint from its original provider under its terms, using the exact revision in the [model card](model-card.DRAFT.md). Source `config.json` SHA-256: `a59e8d88cbf8352cccdbc974c99e58e9b60a5a52083ece645e4e60ef8058b76b`; source `model.safetensors.index.json` SHA-256: `275de9d5cafa9580a49d7b89f7fd9ecf1b33706a4ffff83ef9ff40f330c2c7d2`. Pin the environment first, and run a pilot with a separate scratch output before attempting full conversion:

```sh
python conversion/convert_lingsante_mlx.py --mode pilot --source "$SOURCE" --destination "$DESTINATION"
python conversion/convert_lingsante_mlx.py --mode full --source "$SOURCE" --destination "$DESTINATION"
python conversion/audit_lingsante_mlx.py --source "$SOURCE" --destination "$DESTINATION"
```

A full audit reads substantial model data; schedule it away from benchmarking. The independently validated conversion was produced with original source paths. The portable path adapters are not an independent conversion or NVIDIA numerical validation.

## MedMCQA 17A

See [limitations](limitations.md). `benchmarks/medmcqa/` includes portable copies of the frozen runner and audit source; they still verify their exact protocol, cohort, schedule, runtime and frozen-engine evidence. They require `PRAVIDA_MODEL_DIR`, `PRAVIDA_TOOLS_DIR`, `PRAVIDA_FROZEN_ENGINE`, `PRAVIDA_MEDMCQA_WORKDIR`, `PRAVIDA_MEDMCQA_VALIDATION` and (for the runner) `PRAVIDA_SERVER_LOG`. Use only in a separate work directory populated with lawfully obtained artifacts; the runner and audit can write results and raw outputs there. Never publish those raw outputs. The frozen raw cohort bundle and some prerequisite snapshots are intentionally omitted pending redistribution review. Exact end-to-end external re-execution remains unverified. The aggregate comparison tables can be reviewed without any dataset content.
