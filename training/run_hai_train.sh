#!/bin/bash
#SBATCH --account=eae
#SBATCH --partition=hai
#SBATCH --exclude=haic-hgx-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --job-name=maps_baseline
#SBATCH --output=runs/%j/stdout.log
#SBATCH --error=runs/%j/stderr.log

set -euo pipefail
mkdir -p "runs/${SLURM_JOB_ID}"

METHOD="$1"   # act | diffusion
DATASET="$2"  # e.g. data_preprocessing/data/lerobot/guidance_mb_p5
shift 2

SCRIPT="training/train_${METHOD}.py"
if [ ! -f "$SCRIPT" ]; then
    echo "Unknown method '$METHOD' (expected act or diffusion)" >&2
    exit 1
fi

conda run --no-capture-output -n MAPS \
    python "$SCRIPT" \
    --preload_ram \
    --dataset "$DATASET" \
    --out "runs/${SLURM_JOB_ID}/ckpt" \
    "$@"
