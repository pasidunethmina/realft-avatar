#!/bin/bash
# tilt_test.sh <offset deg> <source bench dir> <output dir> <sid...>: people re-rendered with a constant head-pitch correction, re-aligned.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; R3=/home/pasindu/lite_runs/realft/r3/best.pt
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
o=$1; SRC=$2; DST=$3; shift 3
for s in "$@"; do A=/home/pasindu/ava256/$SRC/$s; b=/home/pasindu/ava256/$DST/$o/$s; mkdir -p $b
  for f in meta.json ref.png drive.npz targets; do ln -sfn $A/$f $b/$f; done
  nice -n 10 $SF -I $M/render.py $b --head-pitch=$o --models gagavatar,semface --refiner ours_realft3=$R3:sparse > $b/render.out 2>&1 || { echo "FAIL render $o $s"; tail -2 $b/render.out; exit 1; }
  nice -n 10 $SF -I $M/realign.py $b 2>&1 | grep "scale spread"; done
