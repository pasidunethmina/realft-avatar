#!/bin/bash
# train the real-frame refiner, then render it (no refresh, and fused with 2 refreshes) and score all
cd "/home/pasindu/Lightweight model"
until grep -q MOREDONE /home/pasindu/ava256/more_people.log 2>/dev/null; do sleep 120; done
echo "$(date "+%F %T") prepped people: $(ls ~/ava256/realft | wc -l)" >> files/multiview-bench/realft2_chain.log
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
RUN=/home/pasindu/lite_runs/realft/r2
L=files/multiview-bench/realft2_chain.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPU 0 is shared (agra's jobs come and go): wait for >= 7 GB free, retry after an OOM
ok=0
for try in 1 2 3 4 5 6 7 8; do
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -ge 4200 ]; do sleep 120; done
  rm -rf $RUN; mkdir -p $RUN
  if nice -n 10 $SF -I tools/train_realft.py --data ~/ava256/realft --init ~/lite_runs/splat_refiner/sparse50k_b5/student.pt \
      --run-dir $RUN --steps 12000 --batch 4 --val-every 1000 > $RUN.log 2>&1; then ok=1; break; fi
  echo "$(date '+%F %T') train attempt $try failed: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RUN.log)" >> $L
  sleep 300
done
[ $ok = 1 ] || { echo "train failed" >> $L; exit 1; }
echo "$(date '+%F %T') trained: $(tail -1 $RUN.log)" >> $L
for b in $(ls -d ~/ava256/bench/*/); do
  nice -n 10 $SF -I files/multiview-bench/render.py $b --models "" --refiner ours_realft2=$RUN/best.pt:sparse > /dev/null 2>&1 || echo "render failed $b" >> $L
done
echo "$(date '+%F %T') rendered ours_realft2" >> $L
nice -n 10 $SF -I files/multiview-bench/fused_render.py --tau 5 --front-bias 20 --refiner $RUN/best.pt --name fused_realft2 \
  $(ls -d ~/ava256/bench/*/) > files/multiview-bench/fused_realft2.log 2>&1 || echo "fused failed" >> $L
echo "$(date '+%F %T') rendered fused_realft2" >> $L
nice -n 10 /home/pasindu/lite-venv/bin/python -I files/multiview-bench/score.py $(ls -d ~/ava256/bench/*/) \
  --arms sparse,ours_realft,ours_realft2,fused_sparse,fused_realft,fused_realft2 --json files/multiview-bench/scores_realft2.json 2>&1 | grep -vi warn > files/multiview-bench/realft2_score.log
echo "$(date '+%F %T') ALLDONE" >> $L
