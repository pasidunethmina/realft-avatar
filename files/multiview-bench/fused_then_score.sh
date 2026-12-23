#!/bin/bash
cd "/home/pasindu/Lightweight model"
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0
nice -n 10 /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/multiview-bench/fused_render.py \
  --tau 5 --front-bias 20 $(ls -d ~/ava256/bench/*/) > files/multiview-bench/fused_render.log 2>&1
nice -n 10 /home/pasindu/lite-venv/bin/python -I files/multiview-bench/score.py $(ls -d ~/ava256/bench/*/) \
  --json files/multiview-bench/scores_fused.json 2>&1 | grep -vi warn > files/multiview-bench/fused_score.log
echo "$(date '+%F %T') ALLDONE" >> files/multiview-bench/fused_score.log
