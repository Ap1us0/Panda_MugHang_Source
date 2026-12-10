#!/usr/bin/env bash
# Collect tiny disjoint banks, train a smoke actor and run native evaluation.
set -euo pipefail

release_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$release_root"
run_root="${1:-logs/panda_smoke}"
export CLAB_MUG_HANG_ROBOT=panda
export CLAB_MUG_HANG_PREGRASP=1
export CLAB_PANDA_OPEN_POS=0.032
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

mkdir -p -- "$run_root"
collector=(--task mug_hang --per-type 4 --num-envs 32 --proposal-workers 2
           --device cuda:0 --cuda-graph-mode plain --nconmax 512 --njmax 2048)
uv run --locked clab resets collect "${collector[@]}" --split train --seed 42 \
  --output "$run_root/train.pt"
uv run --locked clab resets collect "${collector[@]}" --split test --seed 999 \
  --output "$run_root/test.pt"
uv run --locked clab train supermimic --task mug_hang --reset-bank "$run_root/train.pt" \
  --output "$run_root/train_run" --num-envs 16 --seed 5 --device cuda:0 \
  --cuda-graph-mode plain --nconmax 512 --njmax 2048 --logger none --smoke
uv run --locked clab eval policy --task mug_hang --algorithm supermimic \
  --checkpoint "$run_root/train_run/model_000003.pt" --reset-bank "$run_root/test.pt" \
  --num-envs 8 --episodes-per-type 2 --seeds 123 --split-label held_out \
  --device cuda:0 --cuda-graph-mode plain --output "$run_root/eval.json"
