#!/bin/bash
# Model 1 Large and Model 2 trained exactly like version 7 of Model 1 Aug: same images (synth6 +
# synth7_dark), random colour/zoom changes, tilt 30, 40 epochs, early stop after 6, seeds 0 and 1.
# Four GPUs at once:
#     sbatch msi/networks.sbatch
#   task 0: model1_large_aug -> runs/v7_large        task 1: model1_large_aug -> runs/v7_large_seed1
#   task 2: model2_aug       -> runs/v7_model2       task 3: model2_aug       -> runs/v7_model2_seed1
#SBATCH --job-name=armor_nets
#SBATCH --account=csci4521
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40g
#SBATCH --time=06:00:00
#SBATCH --output=msi/logs/%x_%A_%a.log
set -euo pipefail
export PYTHONUNBUFFERED=1
task=${SLURM_ARRAY_TASK_ID:-0}
seed=$((task % 2))
if [ "$task" -lt 2 ]; then model=model1_large_aug; run=v7_large; else model=model2_aug; run=v7_model2; fi
[ "$seed" = 0 ] || run=${run}_seed$seed
echo "task $task: $model seed $seed -> runs/$run"
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python tools/train_trial.py --version regular --models "$model" --run "$run" --seed "$seed" \
    --epochs 40 --patience 6 --tilt 30 \
    --train data/synth6/train data/synth7_dark/train --val data/synth6/val data/synth7_dark/val
echo "DONE $run"
