#!/bin/bash
# Train Model 1 Aug twice (seeds 0 and 1), each on its own GPU:
#     sbatch msi/train.sbatch v6_long      (or v7, v8)
# Same settings as on the PC. Checkpoints: runs/<name>/ and runs/<name>_seed1/
#SBATCH --job-name=armor
#SBATCH --account=csci4521
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40g
#SBATCH --time=05:00:00
#SBATCH --output=msi/logs/%x_%A_seed%a.log
set -euo pipefail
export PYTHONUNBUFFERED=1
name=${1:?which run? v6_long, v7 or v8}
case $name in
    v6_long) sets="synth6";                                         tilt=0  ;;   # version 6 images, only trained longer
    v7)      sets="synth6 synth7_dark";                             tilt=30 ;;
    v8)      sets="synth8 synth8_dark synth8_black synth8_empty";   tilt=30 ;;
    *) echo "unknown run: $name"; exit 1 ;;
esac
seed=${SLURM_ARRAY_TASK_ID:-0}
run=$name; [ "$seed" = 0 ] || run=${name}_seed$seed
train=(); val=()
for s in $sets; do train+=("data/$s/train"); val+=("data/$s/val"); done
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python tools/train_trial.py --version regular --models model1_aug --run "$run" --seed "$seed" \
    --epochs 40 --patience 6 --tilt "$tilt" --train "${train[@]}" --val "${val[@]}"
echo "DONE $run"
