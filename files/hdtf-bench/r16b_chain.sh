#!/usr/bin/env bash
# r16b (FINAL_PROTOCOL addendum (o)): r15 recipe + --w-tpair 4.0 --tpair-pool 8, train, freeze step 6000, development checks on HDTF test + test1.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; R=/home/pasindu/lite_runs/realft; RD=$R/r16b; B=/home/pasindu/hdtf_bench
T1=/home/pasindu/realvid_bench/test1; ARMS=gagavatar,semface,ours_r15,ours_r16b
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$H/r16b_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
pick_gpu(){ while true; do g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
  [ "${g#*, }" -ge "$1" ] && { export CUDA_VISIBLE_DEVICES=${g%%,*}; say "GPU ${g%%,*} (${g#*, } MB free)"; return; }; sleep 120; done; }
say START
[ "$(sha1sum $R/r10/chosen.pt | cut -c1-40)" = b1f0580dc9c6126eeb2ae17f3f4278c9c5d60305 ] || { say "r10 sha mismatch"; exit 1; }
[ "$(sha1sum $R/r13_wide5_init.pt | cut -c1-40)" = d6bbea1089a04a27b26e4f98f40b0e9460ebeba8 ] || { say "init sha mismatch"; exit 1; }
mkdir -p $RD
( until [ -s $RD/log.jsonl ] && [ $(wc -l < $RD/log.jsonl) -ge 5 ]; do sleep 60; pgrep -f "train_realft.py.*$RD " >/dev/null || [ ! -e $RD ] || true; done
  v=$(python3 -c "import json; L=[json.loads(l) for l in open('$RD/log.jsonl')]; print(L[4]['val']['0-96']['dists_vs_gaga_pct'])")
  say "step 2000 val 0-96 DISTS $v% (rule: stop if above -8.0)"
  if python3 -c "import sys; sys.exit(0 if $v > -8.0 else 1)"; then touch $RD/EARLY_STOP; pkill -f "train_realft.py.*$RD "; say "EARLY STOP"; fi ) &
for try in 1 2 3; do
  [ -e $RD/EARLY_STOP ] && { say "not scored (early stop)"; exit 0; }
  [ -e $RD/step06000.pt ] && break
  rm -f $RD/log.jsonl $RD/step*.pt $RD/best.pt; pick_gpu 14000; say "train try $try"
  nice -n 10 $SF -I tools/train_realft.py --data /home/pasindu/ava256/realft --data /home/pasindu/hdtf_realft --init $R/r13_wide5_init.pt --full-splat \
    --run-dir $RD --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 --steps 6000 --batch 4 --lr 1e-4 --w-l1 1.0 \
    --w-teacher 0.5 --teacher-res 512 --antialias --w-hf 2.0 --match-colour --w-glow 2.0 --w-tint 1.0 --keep-all --val-every 500 \
    --val-n 400 --seed 0 --real-frac 0.5 --track-cache /home/pasindu/hdtf_realft/.track_all.pt --w-full 1.0 --full-min-iou 0.9 --full-outside 6 --accum 2 --avatars-on-cpu --w-tpair 4.0 --tpair-pool 8 > $RD.log 2>&1 && break
  say "TRAIN FAIL try $try: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RD.log)"; cp $RD.log $RD.try$try.log; sleep 300
done
[ -e $RD/EARLY_STOP ] && { say "not scored (early stop)"; exit 0; }
[ -e $RD/step06000.pt ] || { say "TRAIN GAVE UP"; exit 1; }
cp $RD/step06000.pt $RD/final.pt; chmod a-w $RD/final.pt; CK=$RD/final.pt
say "TRAINED; r16b = step 6000, sha1 $(sha1sum $CK | cut -c1-12)"
pick_gpu 6000
for b in $B/*/ /home/pasindu/hdtf_cross/*/ $T1/; do nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r16b=$CK:anchor > $b/render_r16b.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
nice -n 10 $SF -I $RV/motion_amp.py $T1 $ARMS > $RV/test1_motion_r16b.txt 2>&1
nice -n 10 $SF -I $RV/flicker.py $T1 $ARMS > $RV/test1_flicker_r16b.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $ARMS --json $RV/fvd_test1_r16b.json > $RV/test1_fvd_r16b.txt 2>&1 || say "FAIL fvd test1"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r16b.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $ARMS --frames 100000 --json $RV/std_test1_r16b.json > $RV/test1_std_r16b.txt 2>&1 || say "FAIL std test1"
say "test1 done"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $ARMS --json $H/fvd_hdtf_test_r16b.json > $H/hdtf_fvd_r16b.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/scores_hdtf_test_r16b.json > $H/hdtf_test_r16b_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $ARMS --json $H/std_hdtf_test_r16b.json > $H/std_hdtf_test_r16b.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py /home/pasindu/hdtf_cross/* --arms $ARMS --json $H/cross_hdtf_test_r16b.json > $H/cross_hdtf_test_r16b.txt 2>&1 || say "FAIL cross"
say ALLDONE
