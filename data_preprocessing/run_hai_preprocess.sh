#!/bin/bash
#SBATCH --job-name=sonogym_preprocess
#SBATCH --account=eae
#SBATCH --partition=hai
#SBATCH --exclude=haic-hgx-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/hai/scratch/mrvlim/MAPS/runs/%j/slurm.out
#SBATCH --error=/hai/scratch/mrvlim/MAPS/runs/%j/slurm.err

# Usage:
#   1) Pull raw rollouts from AutoDL:
#      rsync -avP -e 'ssh -p 34444' root@connect.westb.seetacloud.com:/root/autodl-tmp/raw_rollouts/<name>/ data_preprocessing/data/raw/<name>/
#   2) Submit on hai (CPU job; create runs/$JID before releasing so Slurm can open log files):
#      JID=$(sbatch --hold --parsable --exclude=haic-hgx-1 data_preprocessing/run_hai_preprocess.sh data_preprocessing/data/raw/<name> data_preprocessing/data/lerobot/<name>)
#      mkdir -p "runs/$JID" && echo "Convert <name> raw rollouts to GR00T-H LeRobot v2.1." > "runs/$JID/why.txt"
#      scontrol release "$JID"

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"

RAW_DIR="${1:?Usage: sbatch run_hai_preprocess.sh <raw_dir> <out_dir> [extra_args...]}"
OUT_DIR="${2:?Usage: sbatch run_hai_preprocess.sh <raw_dir> <out_dir> [extra_args...]}"
shift 2

REPO_ROOT="/hai/scratch/mrvlim/MAPS"
CONDA_BIN="/hai/scratch/mrvlim/miniconda/bin/conda"

mkdir -p "$REPO_ROOT/runs/$SLURM_JOB_ID"
cd "$REPO_ROOT"

"$CONDA_BIN" run --no-capture-output -n MAPS \
    python data_preprocessing/build_lerobot_v2.py \
        --raw_dir "$RAW_DIR" \
        --out_dir "$OUT_DIR" \
        --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
