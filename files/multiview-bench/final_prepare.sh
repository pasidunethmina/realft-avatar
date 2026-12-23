#!/bin/bash
# Prepare, track, render and align the FINAL people. Deliberately does NOT score (FINAL_PROTOCOL.md gate).
cd "/home/pasindu/Lightweight model"; L=files/multiview-bench/final_prepare.log; AVA=/home/pasindu/ava256; F=$AVA/bench_final
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; R3=/home/pasindu/lite_runs/realft/r3/best.pt; O=files/multiview-bench/final_out; mkdir -p $O $F
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0
waitgpu() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -gt 4500 ]; do sleep 60; done; }
run() { local tag=$1; shift; for t in 1 2 3; do waitgpu; nice -n 10 "$@" > $O/$tag.out 2>&1 && return 0; echo "$(date +%T) FAIL $tag try $t: $(grep -oE '[A-Za-z]*Error.*' $O/$tag.out | tail -1 | cut -c1-120)" >> $L; sleep 60; done; return 1; }
one() { local c=$1 sid=${1##*--}; local b=$F/$sid
  [ -s $b/meta.json ] || run ${sid}_prep /home/pasindu/lite-venv/bin/python -I files/multiview-bench/prepare.py $AVA/data_test/$c $b || return 1
  [ -s $b/drive.npz ] || run ${sid}_track $SF tools/video_to_kp.py --video $b/frontal.avi --track-ref $b/ref.png --out $b/drive.npz --no-smooth || return 1
  run ${sid}_render $SF -I files/multiview-bench/render.py $b --models gagavatar,semface,sparse --refiner ours_realft3=$R3:sparse || return 1
  run ${sid}_fused $SF -I files/multiview-bench/fused_render.py --tau 2 --front-bias 20 --refiner $R3 --name fused_realft3 $b || return 1
  cp files/multiview-bench/fused_realft3_log.json $O/${sid}_fused_log.json
  run ${sid}_align $SF -I files/multiview-bench/realign.py $b || return 1
  echo "$(date +%T) ready $sid: $(grep 'scale spread' $O/${sid}_align.out) | refreshes $(python3 -c "import json;print(sum(len(v['refreshes']) for v in json.load(open('$O/${sid}_fused_log.json'))['people'].values()))")" >> $L; }
cp files/multiview-bench/fused_realft3_log.json files/multiview-bench/fused_realft3_testset_log.json
done_ids=" "
while :; do fin=0; grep -q FETCHDONE $AVA/fetch_final.log 2>/dev/null && fin=1
  for c in $(grep ' ok ' $AVA/fetch_final.log 2>/dev/null | awk '{print $3}'); do
    case "$done_ids" in *" $c "*) ;; *) done_ids="$done_ids$c "; one $c || echo "$(date +%T) GAVE UP $c" >> $L;; esac; done
  [ $fin = 1 ] && break; sleep 30; done
echo "$(date '+%F %T') PREPAREDONE" >> $L
