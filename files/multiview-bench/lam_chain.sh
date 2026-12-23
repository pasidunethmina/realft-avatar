#!/bin/bash
# LAM on the 12 final people (FINAL_PROTOCOL.md, 19 Dec LAM addendum): track + render each, then score once. GPU 1.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; L=$M/lam_final.log; F=/home/pasindu/ava256/bench_final; P=/home/pasindu/lite-venv/bin/python
waitgpu() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)" -gt 8000 ]; do sleep 60; done; }
ls $M/scores_lam_*.json > /dev/null 2>&1 && { echo "ALREADY SCORED LAMSTOP" >> $L; exit 1; }
ok=0
for b in $F/*/; do s=$(basename $b); O=$M/final_out/${s}_lam.out
  for t in 1 2 3; do waitgpu; /home/pasindu/lam_eval/run_lam.sh "$PWD/$O" ${b%/} && { cp $M/lam_log.json $M/final_out/${s}_lam_log.json; ok=$((ok+1))
      echo "$(date +%T) ok $s: $(grep -aE '^tracked|scale spread' $O | tr '\n' ' ') iris misses $(grep -acE 'Empty iris|Failed to get iris' $O)" >> $L; break; }
    cp "$O" ${O%.out}_try$t.out; echo "$(date +%T) FAIL $s try $t: $(grep -aoE '[A-Za-z]*Error.*' $O | tail -1 | cut -c1-140)" >> $L; sleep 30; done; done
echo "$(date +%T) people rendered: $ok of 12" >> $L; [ $ok -ge 10 ] || { echo "too few, not scoring LAMSTOP" >> $L; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
for S in 512 256; do waitgpu; nice -n 10 $P -I $M/score.py $F/*/ --align geo --size $S --arms ours_realft3,fused_realft3,lam --json $M/scores_lam_$S.json > $M/lam_score_$S.log 2>&1 || { echo "score $S failed LAMSTOP" >> $L; exit 1; }
  for B in gagavatar ours_realft3; do echo "=== LAM $S, base $B" >> $L; BASE=$B ARMS=lam $P $M/ci_report.py $M/scores_lam_$S.json >> $L 2>&1; done; done
echo "$(date '+%F %T') LAMDONE" >> $L
