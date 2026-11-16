#!/bin/bash
#SBATCH --job-name=hindi_dl
#SBATCH --partition=leshem.q
#SBATCH --gres=gpu:pro_6000:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/home/adamga/torchtitan/logs/%j_hindi_download.out
#SBATCH --error=/home/adamga/torchtitan/logs/%j_hindi_download.err

set -euo pipefail
cd /home/adamga/torchtitan

# /home is full -> keep ALL HF caches on the group filesystem.
export HF_HOME=/home/adamga/leshemg/adamga/hf_home
mkdir -p "$HF_HOME"

# Stage transient parquet shards on the fast node-local SSD ($TMPDIR), not NFS.
export HINDI_STAGING_DIR="${TMPDIR:-/tmp}/hindi_parquet_staging"
mkdir -p "$HINDI_STAGING_DIR"

PY=/home/adamga/torchtitan/.venv/bin/python

echo "=== node: $(hostname) | start: $(date) ==="
echo "=== staging: $HINDI_STAGING_DIR (local SSD) | HF_HOME: $HF_HOME ==="

# 1) Parallel sharded download of the first 80M docs -> JSONL on the group FS.
$PY data_download/fineweb-edu-hindi_download.py --target-docs 80000000 --workers 24

# 2) Pre-warm the Qwen-32B model into HF_HOME so the GPU dict job is pure compute (node has internet).
echo "=== pre-fetching Qwen2.5-32B-Instruct into HF cache ($(date)) ==="
$PY - <<'PYEOF'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-32B-Instruct")
print("Qwen cached at:", p)
PYEOF

echo "=== DONE: $(date) ==="
