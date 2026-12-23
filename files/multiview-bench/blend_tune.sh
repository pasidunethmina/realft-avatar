#!/usr/bin/env bash
# Tune view-refresh fusion (tau, front-bias) on TRAINING people that refiner r1 never saw.
# Selection rule, fixed before any result: lowest mean DISTS % vs ours_realft over the bands
# 10-25 .. 70-95 (equal weight per band); LPIPS reported alongside, not used to pick.
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
LITE=/home/pasindu/lite-venv/bin/python
AVA=/home/pasindu/ava256; T=$AVA/bench_tune
R1=/home/pasindu/lite_runs/realft/r1/best.pt
L=files/multiview-bench/blend_tune.log
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0
NOISE='^W0000|^I0000|Warning|warn|tqdm|pos_axes|tform|mini_batch|image_data'
waitgpu() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -gt 4000 ]; do sleep 60; done; }
for sid in BPM833 BUS250 CMZ386 CVR434 CYQ521 DAT749; do
  cap=$(grep -- "--$sid" $AVA/train_ids.txt); b=$T/$sid
  grep -q -- "--$sid" $AVA/test_ids.txt && { echo "REFUSE test person $sid" >> $L; exit 1; }
  [[ -s $b/meta.json ]] || $LITE -I files/multiview-bench/prepare.py $AVA/data/$cap $b >> $L 2>&1
  for t in 1 2 3; do [[ -s $b/drive.npz ]] && break; waitgpu
    $SF tools/video_to_kp.py --video $b/frontal.avi --track-ref $b/ref.png --out $b/drive.npz --no-smooth 2>&1 | grep -vE "$NOISE" | tail -1 >> $L; done
  [[ -f $b/renders/.done ]] || { waitgpu; nice -n 10 $SF -I files/multiview-bench/render.py $b --models gagavatar \
      --refiner ours_realft=$R1:sparse 2>&1 | grep -vE "$NOISE" | tail -1 >> $L && touch $b/renders/.done; }
  echo "$(date +%T) bench $sid" >> $L
done
ARMS=ours_realft
for tau in 2 5 10; do for fb in 10 20 30; do
  n=fz_t${tau}_b${fb}; ARMS=$ARMS,$n; waitgpu
  for try in 1 2 3; do       # a failed render (e.g. out of GPU memory on the shared card) is retried, never skipped
    nice -n 10 $SF -I files/multiview-bench/fused_render.py --tau $tau --front-bias $fb --refiner $R1 --name $n $T/*/ \
       > files/multiview-bench/$n.out 2>&1 && break
    echo "fused failed $n try $try: $(grep -m1 -oE '[A-Za-z]*Error[^ ]*' files/multiview-bench/$n.out)" >> $L; sleep 120; waitgpu
  done
  echo "$(date +%T) rendered $n refreshes: $(python3 -c "import json;d=json.load(open('files/multiview-bench/${n}_log.json'))['people'];print(sum(len(v['refreshes']) for v in d.values()))")" >> $L
done; done
waitgpu
nice -n 10 $LITE -I files/multiview-bench/score.py $T/*/ --arms $ARMS --json files/multiview-bench/scores_blend_tune.json \
  2>&1 | grep -vi warn > files/multiview-bench/blend_tune_score.log
echo "$(date +%T) TUNEDONE" >> $L
