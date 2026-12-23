#!/usr/bin/env bash
# Replaces queue_base5.sh from 16 Dec 19:00 (full_b5 already training on GPU 1):
# score v6.0 sparse, run sparse50k_b5 on GPU 0 now that it is free, score both b5 arms.
#   setsid nohup bash files/v6.0-splat-refiner/rest_v61.sh > ~/lite_runs/splat_refiner/rest_v61.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
OUT=/home/pasindu/lite_runs/splat_refiner
TR=/mnt/pasindu_drive/semface_data/refiner_tracked
log() { echo "$(date '+%F %T') $*"; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
done_() { grep -qE "^done at step|Traceback" $OUT/$1/train.log 2>/dev/null; }

log "score sparse50k"; GPU=0 bash files/v6.0-splat-refiner/score_arm.sh sparse50k 2>&1 | sed -n '/^scored/,$p'

GPU_S=0; until (( $(free 0) >= 15000 )); do
  if done_ full_b5; then GPU_S=1; break; fi; sleep 120; done
log "start sparse50k_b5 on GPU $GPU_S"
mkdir -p $OUT/sparse50k_b5
CUDA_VISIBLE_DEVICES=$GPU_S LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl nice -n 10 \
  /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/train_splat_refiner.py --sparse-budget 50000 \
  --preset base5 --refs --refs-from-tracked $TR/train --holdout-from-tracked $TR/holdout \
  --pairs /mnt/pasindu_drive/semface/outputs/refiner/server_seed/flame_codes_v2.npz \
  --tracked-dir $OUT/tracked --gs-device cpu \
  --steps 20000 --batch 8 --buffer 128 --buffer-device cpu --fresh 4 --teacher-chunk 4 \
  --ckpt-every 1000 --sample-every 1000 --val 8 --val-holdout 4 --seed 0 --resume \
  --run-dir $OUT/sparse50k_b5 --out $OUT/sparse50k_b5/student.pt 2>&1 \
  | grep --line-buffered -vE "^W0000|^I0000|Warning|warn\(|UserWarning" > $OUT/sparse50k_b5/train.log &

until done_ full_b5; do sleep 120; done
log "full_b5: $(grep -E '^done|Error' $OUT/full_b5/train.log | tail -1)"
GPU=1 bash files/v6.0-splat-refiner/score_arm.sh full_b5 2>&1 | sed -n '/^scored/,$p'
wait
log "sparse50k_b5: $(grep -E '^done|Error' $OUT/sparse50k_b5/train.log | tail -1)"
GPU=1 bash files/v6.0-splat-refiner/score_arm.sh sparse50k_b5 2>&1 | sed -n '/^scored/,$p'
log ALLDONE
