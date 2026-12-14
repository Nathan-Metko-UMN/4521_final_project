#!/bin/bash
# Five minute check that the GPU and the code work:  sbatch msi/test.sbatch
#SBATCH --job-name=armor_test
#SBATCH --account=csci4521
#SBATCH --partition=interactive-gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24g
#SBATCH --time=00:15:00
#SBATCH --output=msi/logs/%x_%j.log
set -euo pipefail
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,driver_version --format=csv
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot use the GPU'; print('GPU works:', torch.cuda.get_device_name(0))"
# one epoch on a small validation set, only to see that everything runs
small=$(for d in data/*/val; do echo "$(ls "$d/images" | wc -l) $d"; done | sort -n | head -1 | cut -d' ' -f2)
.venv/bin/python tools/train_trial.py --version regular --models model1_aug --run test --epochs 1 --tilt 30 --train "$small" --val "$small"
echo "TEST PASSED"
