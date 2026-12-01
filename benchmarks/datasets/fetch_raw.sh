#!/usr/bin/env bash
# Phase 1 acquisition at pinned revisions. Downloads DATA ONLY; nothing downloaded is executed.
# Usage: benchmarks/datasets/fetch_raw.sh <raw_dir>   (needs: git, curl, python3 venv with huggingface_hub + gdown + pyarrow)
set -euo pipefail
RAW="${1:?raw dir}"; mkdir -p "$RAW"/{hf,gdrive_medqa}
PY="${PY:-python3}"
export HF_HOME="${HF_HOME:-$RAW/../hf-cache-store}"

# GitHub sources pinned to the commits recorded in benchmarks/datasets/data_manifest.json
clone_pinned () { # url dir commit
  [ -d "$RAW/$2/.git" ] || git clone -q "$1" "$RAW/$2"
  git -C "$RAW/$2" -c advice.detachedHead=false checkout -q "$3"
}
clone_pinned https://github.com/pubmedqa/pubmedqa.git gh_pubmedqa 1cbae8e92f72f20c8d3747cbb3bf5bc53554d997
clone_pinned https://github.com/jind11/MedQA.git gh_medqa 27b02f66aac217933c9648a06f82e9f720377925

# Hugging Face snapshots pinned by revision
"$PY" - "$RAW" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
raw = sys.argv[1]
for repo, rev, pat in [
    ("GBaker/MedQA-USMLE-4-options", "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18", None),
    ("bigbio/med_qa", "484a6c066fe8e75c83edea0c88b5169316714fcd", ["README.md", "med_qa_en_*/*", ".gitattributes"]),
    ("qiaojin/PubMedQA", "9001f2853fb87cab8d220904e0de81ac6973b318", None),
]:
    snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=pat, local_dir=f"{raw}/hf/{repo.replace('/', '__')}")
    print("ok", repo, rev)
PYEOF

# Original MedQA archive (Google Drive link from the jind11/MedQA README); verify against the recorded hash
ZIP="$RAW/gdrive_medqa/medqa_data.zip"
[ -f "$ZIP" ] || "$PY" -m gdown 1ImYUSLk9JbgHXOemfvyiDiirluZHPeQw -O "$ZIP"
EXPECT=1c2ca8130b3d86d9a99a432ab9bef14f3bb9807bef20facd9ac86ba36960f629
GOT=$( (command -v sha256sum >/dev/null && sha256sum "$ZIP" || shasum -a 256 "$ZIP") | awk '{print $1}')
[ "$GOT" = "$EXPECT" ] || { echo "MedQA zip hash mismatch: $GOT"; exit 3; }
( cd "$RAW/gdrive_medqa" && unzip -q -o medqa_data.zip 'data_clean/questions/US/*' -x '*.DS_Store' )
echo "raw acquisition complete: $RAW"
