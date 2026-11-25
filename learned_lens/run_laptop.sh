#!/usr/bin/env bash
# Run from the challenge checkout on the authenticated laptop.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
for split in dev heldout; do
  test -s ".leaderboard/experiments/$split/coda/readouts.jsonl" || { echo "Missing saved coda results for $split"; exit 1; }
done
"$py" learned_lens/head.py
"$py" learned_lens/collect.py train --groups 80
"$py" learned_lens/collect.py validation --groups 16
for split in dev heldout; do "$py" learned_lens/collect.py "$split"; done

remote=/mnt/data1/sra/medhansh/looped-lens-trained
ssh sra@omen "mkdir -p '$remote/.leaderboard/learned' '$remote/learned_lens'"
rsync -aP .leaderboard/learned/{train,validation,head.safetensors} "sra@omen:$remote/.leaderboard/learned/"
rsync -a learned_lens/{train.py,run_gpu.sh} "sra@omen:$remote/learned_lens/"
ssh sra@omen "cd '$remote' && bash learned_lens/run_gpu.sh"
rsync -aP "sra@omen:$remote/.leaderboard/learned/adapter.safetensors" .leaderboard/learned/
for split in dev heldout; do "$py" learned_lens/score.py "$split"; done
