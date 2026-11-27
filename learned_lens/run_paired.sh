#!/usr/bin/env bash
# Pilot collection and CPU training. Run from a shell with an NDIF key.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
challenge=${1:-"$repo/../looped-lens-challenge"}
work=${2:-"$repo/.leaderboard/paired-pilot-v2"}
python="$challenge/.venv/bin/python"
head="$challenge/.leaderboard/learned/head.safetensors"
legacy="$challenge/.leaderboard/learned/adapter.safetensors"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-6}

if [[ ! -x "$python" || ! -s "$head" || ! -s "$legacy" ]]; then
  echo "The challenge environment, vocabulary head and previous adapter are required in $challenge." >&2
  exit 1
fi

collect=("$python" "$repo/learned_lens/collect_paired.py" --challenge "$challenge" --work "$work")
train=("$python" "$repo/learned_lens/train_paired.py" --challenge "$challenge" --work "$work" --head "$head")

"${collect[@]}" train --groups 160 --max-new-batches 1
"${collect[@]}" dev --groups 20 --max-new-batches 1
"${collect[@]}" dev --groups 20
"${collect[@]}" transfer --groups 20
"${train[@]}" --comparison coda
"${collect[@]}" train --groups 160
"${train[@]}" --legacy-adapter "$legacy" --comparison all
