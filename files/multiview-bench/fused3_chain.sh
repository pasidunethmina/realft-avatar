#!/bin/bash
# After tuning (training people) picks tau/front-bias, render view refresh with refiner r3 on the TEST set and score.
cd "/home/pasindu/Lightweight model"
L=files/multiview-bench/fused3_chain.log
until grep -q TUNEDONE files/multiview-bench/blend_tune.log 2>/dev/null; do sleep 60; done
until grep -q ALLDONE files/multiview-bench/realft3_chain.log 2>/dev/null; do sleep 60; done
/home/pasindu/lite-venv/bin/python -I files/multiview-bench/blend_tune_report.py > files/multiview-bench/blend_tune_report.txt 2>&1
P=$(python3 -c "import json;print(json.load(open('files/multiview-bench/blend_tune_report.json'))['picked'])")
TAU=$(echo $P | sed -E 's/fz_t([0-9]+)_b([0-9]+)/\1/'); FB=$(echo $P | sed -E 's/fz_t([0-9]+)_b([0-9]+)/\2/')
echo "$(date '+%F %T') picked $P: tau $TAU front-bias $FB" >> $L
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0
waitgpu() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -gt 4500 ]; do sleep 60; done; }
for try in 1 2 3; do waitgpu
  nice -n 10 /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/multiview-bench/fused_render.py --tau $TAU --front-bias $FB \
    --refiner /home/pasindu/lite_runs/realft/r3/best.pt --name fused_realft3 $(ls -d ~/ava256/bench/*/) > files/multiview-bench/fused_realft3.out 2>&1 && break
  echo "fused try $try failed" >> $L; sleep 120
done
echo "$(date '+%F %T') rendered fused_realft3, refreshes $(python3 -c "import json;d=json.load(open('files/multiview-bench/fused_realft3_log.json'))['people'];print(sum(len(v['refreshes']) for v in d.values()))")" >> $L
for S in 256 512; do waitgpu
  nice -n 10 /home/pasindu/lite-venv/bin/python -I files/multiview-bench/score.py $(ls -d ~/ava256/bench/*/) --size $S \
    --arms ours_realft3,fused_realft3,fused_sparse --json files/multiview-bench/scores_fused3_$S.json 2>&1 | grep -vi warn > files/multiview-bench/fused3_score_$S.log
  echo "$(date '+%F %T') scored $S" >> $L
done
echo "$(date '+%F %T') FUSED3DONE" >> $L
