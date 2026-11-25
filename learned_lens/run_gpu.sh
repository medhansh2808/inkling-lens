#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PWD/.uv-cache"
if [[ ! -x .venv-gpu/bin/python ]]; then uv venv --python 3.12 .venv-gpu; fi
if ! .venv-gpu/bin/python -c 'import torch,safetensors; assert torch.cuda.is_available()'; then
  uv pip install --python .venv-gpu/bin/python 'torch==2.7.1' --index https://download.pytorch.org/whl/cu128
  uv pip install --python .venv-gpu/bin/python safetensors
fi
.venv-gpu/bin/python -c 'import torch; print("Training GPU:",torch.cuda.get_device_name())'
.venv-gpu/bin/python learned_lens/train.py
