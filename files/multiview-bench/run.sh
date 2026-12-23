#!/usr/bin/env bash
# Multi-view benchmark on Ava-256: every receiver driven from the frontal camera,
# scored against the real frame of each side camera at the same instant.
#   GPU=0 bash files/multiview-bench/run.sh [student_label=checkpoint ...]
# Default students: v2.8. Captures: every prepared ~/ava256/bench/<id>.
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU=${GPU:-0}
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
LITE=/home/pasindu/lite-venv/bin/python
NOISE='^W0000|^I0000|Warning|warn|tqdm|pos_axes|tform|mini_batch|image_data'
students=("$@")
(( ${#students[@]} )) || students=("lite_v28=/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt")
benches=(/home/pasindu/ava256/bench/*/)
for b in "${benches[@]}"; do
  b=${b%/}
  [[ -s $b/drive.npz ]] || CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \
      "$SF" tools/video_to_kp.py --video "$b/frontal.avi" --track-ref "$b/ref.png" --out "$b/drive.npz" \
      --no-smooth 2>&1 | grep -vE "$NOISE" | tail -1
  CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \
      "$SF" -I files/multiview-bench/render.py "$b" 2>&1 | grep -vE "$NOISE"
  for s in "${students[@]}"; do
    for d in "$b"/renders/*/; do
      CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I tools/render_video3d.py --kp "$d/drive.npz" \
          --checkpoint "${s#*=}" --codec FFV1 --out "$d/${s%%=*}.avi" > /dev/null 2>&1
    done
  done
done
CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I files/multiview-bench/score.py "${benches[@]%/}" \
    --json files/multiview-bench/scores.json --sheet files/multiview-bench/sheet.jpg 2>&1 | grep -vi warn
