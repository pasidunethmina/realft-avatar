#!/usr/bin/env bash
# Sparse arm alone on GPU 1, replay buffer on CPU (restarted after the id-cache fix, 16 Dec).
# Same data, seed and steps as the full arm; only where the buffer lives differs.
set -u
cd "$(dirname "$0")/../.."
OUT=/home/pasindu/lite_runs/splat_refiner
TR=/mnt/pasindu_drive/semface_data/refiner_tracked
mkdir -p $OUT/sparse50k
CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl nice -n 10 \
  /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/train_splat_refiner.py --sparse-budget 50000 \
  --refs --refs-from-tracked $TR/train --holdout-from-tracked $TR/holdout \
  --pairs /mnt/pasindu_drive/semface/outputs/refiner/server_seed/flame_codes_v2.npz \
  --tracked-dir $OUT/tracked --gs-device cpu \
  --steps 20000 --batch 8 --buffer 128 --buffer-device cpu --fresh 4 --teacher-chunk 4 \
  --ckpt-every 1000 --sample-every 1000 --val 8 --val-holdout 4 --seed 0 --resume \
  --run-dir $OUT/sparse50k --out $OUT/sparse50k/student.pt 2>&1 \
  | grep --line-buffered -vE "^W0000|^I0000|Warning|warn\(|UserWarning" > $OUT/sparse50k/train.log
echo "$(date '+%F %T') sparse arm ended" >> $OUT/queue.log
