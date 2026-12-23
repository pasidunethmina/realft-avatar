#!/bin/bash
# Re-align and re-score the 12 old test people with the geometric alignment.
cd "/home/pasindu/Lightweight model"; L=files/multiview-bench/rescore_geo.log
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0
ls -d /home/pasindu/ava256/bench/*/ | sed 's#/$##' | xargs -P 3 -n 4 nice -n 10 /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/multiview-bench/realign.py 2>&1 | grep -E "scale spread|Error" >> $L
echo "$(date '+%F %T') aligned $(ls ~/ava256/bench/*/align.npz | wc -l)" >> $L
for S in 512 256; do
  nice -n 10 /home/pasindu/lite-venv/bin/python -I files/multiview-bench/score.py /home/pasindu/ava256/bench/*/ --align geo --size $S \
    --arms semface,sparse,ours_realft2,ours_realft3,fused_sparse,fused_realft3 --json files/multiview-bench/scores_geo_$S.json > files/multiview-bench/geo_score_$S.log 2>&1 &
done; wait
echo "$(date '+%F %T') GEODONE" >> $L
