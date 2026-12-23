#!/bin/bash
# The ONE-TIME final scoring (FINAL_PROTOCOL.md). Refuses to run twice or on an incomplete set.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; L=$M/final_score.log; F=/home/pasindu/ava256/bench_final
until grep -q PREPAREDONE $M/final_prepare.log; do sleep 60; done
ls $M/scores_final_*.json > /dev/null 2>&1 && { echo "ALREADY SCORED, stopping FINALSTOP" >> $L; exit 1; }
n=$(grep -c "refreshes 2$" $M/final_prepare.log); a=$(ls $F/*/align.npz | wc -l)
[ "$n" = 12 ] && [ "$a" = 12 ] || { echo "only $n ready / $a aligned, not scoring FINALSTOP" >> $L; exit 1; }
export CUDA_VISIBLE_DEVICES=0; P=/home/pasindu/lite-venv/bin/python
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -gt 9000 ]; do sleep 60; done
for S in 512 256; do nice -n 10 $P -I $M/score.py $F/*/ --align geo --size $S --arms semface,sparse,ours_realft3,fused_realft3 \
  --json $M/scores_final_$S.json > $M/final_score_$S.log 2>&1 & done; wait
for S in 512 256; do python3 $M/held_out_cams.py $M/scores_final_$S.json $M/scores_final_${S}_heldout.json $M/final_out/*_fused_log.json >> $L 2>&1
  for V in $S ${S}_heldout; do echo "=== FINAL $V" >> $L; ARMS=semface,sparse,ours_realft3,fused_realft3 $P $M/ci_report.py $M/scores_final_$V.json >> $L 2>&1; done; done
echo "$(date '+%F %T') FINALDONE" >> $L
