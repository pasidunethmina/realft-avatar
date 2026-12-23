#!/usr/bin/env bash
# Start the sparse arm on whichever GPU frees first: GPU 0 once >= 15 GB is free
# (another user's job holds it now), else GPU 1 when the full arm has finished.
cd "$(dirname "$0")/../.."
OUT=/home/pasindu/lite_runs/splat_refiner
TR=/mnt/pasindu_drive/semface_data/refiner_tracked
while true; do
  free0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
  if (( free0 >= 15000 )); then gpu=0; break; fi
  if grep -q "^done at step" $OUT/full/train.log 2>/dev/null; then gpu=1; break; fi
  sleep 120
done
echo "$(date '+%F %T') starting sparse arm on GPU $gpu"
mkdir -p $OUT/sparse50k
CUDA_VISIBLE_DEVICES=$gpu LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl nice -n 10 \
  /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/train_splat_refiner.py --sparse-budget 50000 \
  --refs --refs-from-tracked $TR/train --holdout-from-tracked $TR/holdout \
  --pairs /mnt/pasindu_drive/semface/outputs/refiner/server_seed/flame_codes_v2.npz \
  --tracked-dir $OUT/tracked --gs-device cpu \
  --steps 20000 --batch 8 --buffer 128 --buffer-device cuda --fresh 4 --teacher-chunk 4 \
  --ckpt-every 1000 --sample-every 1000 --val 8 --val-holdout 4 --seed 0 --resume \
  --run-dir $OUT/sparse50k --out $OUT/sparse50k/student.pt 2>&1 \
  | grep --line-buffered -vE "^W0000|^I0000|Warning|warn\(|UserWarning" > $OUT/sparse50k/train.log
echo "$(date '+%F %T') sparse arm ended"
