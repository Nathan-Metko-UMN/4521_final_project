#!/bin/bash
# Train the two version 7 models further, at three learning rates: six runs, each on its own GPU.
#     sbatch msi/continue.sbatch
# Needs runs/v7 and runs/v7_seed1 (msi/pack.py --runs v7 v7_seed1). Same images as version 7.
# Results: runs/v7_more_lr<rate>/ and runs/v7_more_lr<rate>_seed1/
#SBATCH --job-name=armor_more
#SBATCH --account=csci4521
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40g
#SBATCH --time=03:00:00
#SBATCH --output=msi/logs/%x_%A_%a.log
set -euo pipefail
export PYTHONUNBUFFERED=1
rates=(0.0001 0.0003 0.001)
i=${SLURM_ARRAY_TASK_ID:-0}
lr=${rates[$((i % 3))]}
seed=$((i / 3))
from=runs/v7; run=v7_more_lr$lr
if [ "$seed" = 1 ]; then from=runs/v7_seed1; run=${run}_seed1; fi
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python tools/train_trial.py --version regular --models model1_aug --run "$run" --seed "$seed" \
    --init "$from/model1_aug_best.pt" --lr "$lr" --epochs 20 --patience 6 --tilt 30 \
    --train data/synth6/train data/synth7_dark/train --val data/synth6/val data/synth7_dark/val
echo "DONE $run"
