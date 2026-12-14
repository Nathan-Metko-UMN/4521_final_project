#!/bin/bash
# Once, on an MSI login node, inside the armor folder:  bash msi/setup.sh
# Makes a private Python 3.12 in ./.venv with the same package versions as the PC.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p msi/logs runs
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
# its own Python, in the home folder: the GPU nodes may not have the one the login node has
[ -d .venv ] || uv venv --managed-python --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.15.0" "numpy==2.5.5" "opencv-python-headless==5.1.0.95"
.venv/bin/python -c "import torch, cv2, numpy; print('ready: torch', torch.__version__, 'opencv', cv2.__version__)"
echo "Next: sbatch msi/test.sbatch"
