#!/usr/bin/env bash
# v6.0 baseline: SemFace's refiner recipe, unchanged, on the full splat (GPU 1) and on a
# 50k-Gaussian sparse splat (GPU 0), same data, seed and steps. Only the splat differs.
#   setsid nohup bash files/v6.0-splat-refiner/run.sh > ~/lite_runs/splat_refiner/run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
OUT=/home/pasindu/lite_runs/splat_refiner
TR=/mnt/pasindu_drive/semface_data/refiner_tracked
COMMON=(--refs --refs-from-tracked $TR/train --holdout-from-tracked $TR/holdout
        --pairs /mnt/pasindu_drive/semface/outputs/refiner/server_seed/flame_codes_v2.npz
        --tracked-dir $OUT/tracked --gs-device cpu
        --steps 20000 --batch 8 --buffer 128 --buffer-device cuda --fresh 4 --teacher-chunk 4
        --ckpt-every 1000 --sample-every 1000 --val 8 --val-holdout 4 --seed 0 --resume)
arm() {   # name gpu budget
  mkdir -p $OUT/$1
  CUDA_VISIBLE_DEVICES=$2 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl nice -n 10 \
    /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/train_splat_refiner.py --sparse-budget $3 \
    "${COMMON[@]}" --run-dir $OUT/$1 --out $OUT/$1/student.pt 2>&1 \
    | grep --line-buffered -vE "^W0000|^I0000|Warning|warn\(|UserWarning" > $OUT/$1/train.log
}
arm full 1 0 &
arm sparse50k 0 50000 &
wait
echo ALLDONE
