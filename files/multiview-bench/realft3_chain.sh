#!/bin/bash
# r3 = r2 + teacher term at full 512 px (the grid fix). One variable vs r2.
cd "/home/pasindu/Lightweight model"
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; LITE=/home/pasindu/lite-venv/bin/python
RUN=/home/pasindu/lite_runs/realft/r3; L=files/multiview-bench/realft3_chain.log
NOISE='^W0000|^I0000|Warning|warn|tqdm|pos_axes|tform|mini_batch|image_data|WARNING|INFO'
waitgpu() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -ge ${1:-4200} ]; do sleep 120; done; }
ok=0
for try in 1 2 3 4 5 6 7 8; do
  waitgpu 6000; rm -rf $RUN; mkdir -p $RUN
  if nice -n 10 $SF -I tools/train_realft.py --data ~/ava256/realft --init ~/lite_runs/splat_refiner/sparse50k_b5/student.pt \
      --run-dir $RUN --steps 12000 --batch 4 --val-every 1000 --teacher-res 512 > $RUN.log 2>&1; then ok=1; break; fi
  echo "$(date '+%F %T') train attempt $try failed: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RUN.log)" >> $L
  sleep 300
done
[ $ok = 1 ] || { echo "train failed" >> $L; exit 1; }
echo "$(date '+%F %T') trained: $(tail -1 $RUN.log)" >> $L
for b in $(ls -d ~/ava256/bench/*/) ~/ava256/video_check/my_video ~/ava256/video_check/matric_comparison; do
  waitgpu; nice -n 10 $SF -I files/multiview-bench/render.py $b --models "" --refiner ours_realft3=$RUN/best.pt:sparse > /dev/null 2>&1 || echo "render failed $b" >> $L
done
echo "$(date '+%F %T') rendered ours_realft3" >> $L
for v in my_video matric_comparison; do
  nice -n 10 $SF -I files/multiview-bench/video_check.py ~/ava256/video_check/$v $v.mp4 2>&1 | grep -vE "$NOISE" >> files/multiview-bench/video_check3.log
done
echo "$(date '+%F %T') video checked" >> $L
for S in 256 512; do waitgpu
  nice -n 10 $LITE -I files/multiview-bench/score.py $(ls -d ~/ava256/bench/*/) --size $S --arms sparse,semface,ours_realft2,ours_realft3 \
    --json files/multiview-bench/scores_realft3_$S.json 2>&1 | grep -vi warn > files/multiview-bench/realft3_score_$S.log
  echo "$(date '+%F %T') scored $S" >> $L
done
echo "$(date '+%F %T') ALLDONE" >> $L
