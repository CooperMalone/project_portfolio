#!/bin/bash
# Archived SLURM batch script for the UNL Swan cluster.
#SBATCH --job-name=scnn_96e_resume
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint='gpu_v100&gpu_32gb'
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail
export PYTHONUNBUFFERED=1
export xml_catalog_files_libxml2=${xml_catalog_files_libxml2-}

cd /work/cse479/cooperm/scnn_lane
mkdir -p logs

# --- Load Anaconda and activate /work env ---
module load anaconda
for CAND in \
  "/util/opt/anaconda3/etc/profile.d/conda.sh" \
  "/util/opt/anaconda/etc/profile.d/conda.sh" \
  "/util/opt/anaconda/deployed-conda-envs/etc/profile.d/conda.sh" \
  "/util/opt/anaconda/25.3.1/etc/profile.d/conda.sh"
do
  [ -f "$CAND" ] && source "$CAND" && break
done
conda activate /work/cse479/cooperm/envs/scnn_192

# --- Quick sanity ---
python - <<'PY'
import torch, sys
print("python:", sys.executable)
print("torch:", torch.__version__, "| cuda:", torch.version.cuda)
print("cuda built:", torch.backends.cuda.is_built(), "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
PY
nvidia-smi || true

# --- Stage dataset to local scratch (speeds up I/O) ---
echo ">>> Copying dataset to local scratch..."
SCRATCH_DIR="${SLURM_TMPDIR:-/tmp}/culane_run"
mkdir -p "$SCRATCH_DIR"
rsync -a /work/cse479/cooperm/data/culane/ "$SCRATCH_DIR"/
echo ">>> Dataset staged at $SCRATCH_DIR"

# --- Checkpoint path ---
CKPT="/work/cse479/cooperm/runs/scnn_120251114_102220/ep87.pth"
if [ ! -f "$CKPT" ]; then
  echo "ERROR: checkpoint not found at $CKPT"
  exit 1
fi
echo ">>> Resuming from checkpoint: $CKPT"
python - <<PY
import torch
ckpt = torch.load("$CKPT", map_location="cpu")
print("Checkpoint epoch:", ckpt.get("epoch"), "mIoU:", ckpt.get("miou", "n/a"))
PY

# --- Configure paths via env vars (matching staged $SCRATCH_DIR) & patch epochs ---
STAMP="$(date +%Y%m%d_%H%M%S)"
export CULANE_ROOT="$SCRATCH_DIR"
export CULANE_TRAIN_LIST="train.txt"
export CULANE_VAL_LIST="val.txt"
export OUT_DIR="/work/cse479/cooperm/runs/scnn_${STAMP}"
export RESUME_CKPT="$CKPT"

python - <<'PY'
from pathlib import Path
import re

cfgp = Path("config.py")
cfg = re.sub(r'^( *epochs:\s*int\s*=\s*)\d+', r'\g<1>96', cfgp.read_text(), flags=re.M)
cfgp.write_text(cfg)
print("config.py patched: epochs=96; runtime paths configured via environment variables.")
PY

# --- Run training ---
python -u train.py
