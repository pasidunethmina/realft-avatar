#!/bin/bash
set -eu
cd "/home/pasindu/Lightweight model"
export CUDA_VISIBLE_DEVICES=1
export OPENBLAS_NUM_THREADS=1
suite=$HOME/lite_runs/gaga3d_v31
arm=$1
steps=$2
shift 2
mkdir -p "$suite/$arm"
test ! -e "$suite/$arm/log.jsonl"
/home/pasindu/lite-venv/bin/python -I -u tools/train3d.py --out "$suite/$arm" --data /mnt/pasindu_drive/gaga_data --real-data /home/pasindu/real_data/built --real-frac .30 --seed 42 --steps "$steps" --lr 5e-6 --batch 4 --workers 4 --size 512 --ref-size 256 --num-kp 37 --preset m --expression-film --anatomical-heatmaps --local-refine --reference-detail --w-flow 20 --w-gan 0 --w-gan-region 0 --open-mouth-bias 2 --w-expression-region 1 --lip-loss-scale 3 --init-from /mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt --log-every 50 --val-every 250 --save-every 250 "$@" >"$suite/$arm/train.log" 2>&1
