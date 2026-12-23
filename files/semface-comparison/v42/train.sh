#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
runs=$HOME/lite_runs/gaga3d_v31
train=("$HOME/lite-venv/bin/python" -I -u tools/train_direct_expression.py --steps 600)
if [[ ! -f $runs/v42_eyes/last.pt ]]; then
    "${train[@]}" --stage eyes --out "$runs/v42_eyes"
fi
if [[ ! -f $runs/v42_flow/last.pt ]]; then
    "${train[@]}" --stage geometry --init-from "$runs/v42_eyes/best.pt" --out "$runs/v42_flow"
fi
