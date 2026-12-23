#!/usr/bin/env bash
# v6.1: the same two arms at SemFace's real refiner size (preset base5, 3.10 M params).
# Runs on GPU 1 after the v6.0 sparse arm ends: full first, then sparse, then each is scored.
#   setsid nohup bash files/v6.0-splat-refiner/queue_base5.sh > ~/lite_runs/splat_refiner/queue_b5.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
OUT=/home/pasindu/lite_runs/splat_refiner
TR=/mnt/pasindu_drive/semface_data/refiner_tracked
until grep -qE "^done at step|Traceback" $OUT/sparse50k/train.log 2>/dev/null; do sleep 120; done
sleep 60
arm() {   # name budget
  mkdir -p $OUT/$1
  echo "$(date '+%F %T') start $1"
  CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl nice -n 10 \
    /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/train_splat_refiner.py --sparse-budget $2 \
    --preset base5 \
    --refs --refs-from-tracked $TR/train --holdout-from-tracked $TR/holdout \
    --pairs /mnt/pasindu_drive/semface/outputs/refiner/server_seed/flame_codes_v2.npz \
    --tracked-dir $OUT/tracked --gs-device cpu \
    --steps 20000 --batch 8 --buffer 128 --buffer-device cpu --fresh 4 --teacher-chunk 4 \
    --ckpt-every 1000 --sample-every 1000 --val 8 --val-holdout 4 --seed 0 --resume \
    --run-dir $OUT/$1 --out $OUT/$1/student.pt 2>&1 \
    | grep --line-buffered -vE "^W0000|^I0000|Warning|warn\(|UserWarning" > $OUT/$1/train.log
  echo "$(date '+%F %T') end $1: $(grep -E '^done|Error' $OUT/$1/train.log | tail -1)"
}
arm full_b5 0
GPU=0 bash files/v6.0-splat-refiner/score_arm.sh full_b5 2>&1 | tail -9 &
arm sparse50k_b5 50000
wait
GPU=0 bash files/v6.0-splat-refiner/score_arm.sh sparse50k_b5 2>&1 | tail -9
echo "$(date '+%F %T') ALLDONE"
