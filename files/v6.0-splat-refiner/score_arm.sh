#!/usr/bin/env bash
# Score one finished v6.0 arm on the Ava-256 multi-view benchmark.
#   GPU=0 bash files/v6.0-splat-refiner/score_arm.sh full|sparse50k
set -euo pipefail
cd "$(dirname "$0")/../.."
arm=$1; GPU=${GPU:-0}
ck=/home/pasindu/lite_runs/splat_refiner/$arm/student.pt
spec="ours_$arm=$ck"; [[ $arm == sparse* ]] && spec="$spec:sparse"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
LITE=/home/pasindu/lite-venv/bin/python
NOISE='^W0000|^I0000|Warning|warn|tqdm|pos_axes|tform|mini_batch|image_data'
for b in /home/pasindu/ava256/bench/*/; do
  CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \
      "$SF" -I files/multiview-bench/render.py "${b%/}" --models "" --refiner "$spec" 2>&1 | grep -vE "$NOISE"
done
CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I files/multiview-bench/score.py /home/pasindu/ava256/bench/*/ \
    --json files/multiview-bench/scores.json --sheet files/multiview-bench/sheet.jpg 2>&1 | grep -vi warn
