#!/usr/bin/env bash
# r15 (FINAL_PROTOCOL addendum (m)): r13 grown to wide5 + r13 recipe, train, freeze step 6000, development checks on HDTF test + test1.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; R=/home/pasindu/lite_runs/realft; RD=$R/r15; B=/home/pasindu/hdtf_bench
T1=/home/pasindu/realvid_bench/test1; ARMS=gagavatar,semface,ours_r10,ours_r13,ours_r15
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$H/r15_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
pick_gpu(){ while true; do g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
  [ "${g#*, }" -ge "$1" ] && { export CUDA_VISIBLE_DEVICES=${g%%,*}; say "GPU ${g%%,*} (${g#*, } MB free)"; return; }; sleep 120; done; }
say START
[ "$(sha1sum $R/r10/chosen.pt | cut -c1-40)" = b1f0580dc9c6126eeb2ae17f3f4278c9c5d60305 ] || { say "r10 sha mismatch"; exit 1; }
[ "$(sha1sum $R/r13_wide5_init.pt | cut -c1-40)" = d6bbea1089a04a27b26e4f98f40b0e9460ebeba8 ] || { say "init sha mismatch"; exit 1; }
mkdir -p $RD
for try in 1 2 3; do
  [ -e $RD/step06000.pt ] && break
  rm -f $RD/log.jsonl $RD/step*.pt $RD/best.pt; pick_gpu 14000; say "train try $try"
  nice -n 10 $SF -I tools/train_realft.py --data /home/pasindu/ava256/realft --data /home/pasindu/hdtf_realft --init $R/r13_wide5_init.pt --full-splat \
    --run-dir $RD --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 --steps 6000 --batch 4 --lr 1e-4 --w-l1 1.0 \
    --w-teacher 0.5 --teacher-res 512 --antialias --w-hf 2.0 --match-colour --w-glow 2.0 --w-tint 1.0 --keep-all --val-every 500 \
    --val-n 400 --seed 0 --real-frac 0.5 --track-cache /home/pasindu/hdtf_realft/.track_all.pt --w-full 1.0 --full-min-iou 0.9 --full-outside 6 --accum 2 --avatars-on-cpu > $RD.log 2>&1 && break
  say "TRAIN FAIL try $try: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RD.log)"; cp $RD.log $RD.try$try.log; sleep 300
done
[ -e $RD/step06000.pt ] || { say "TRAIN GAVE UP"; exit 1; }
cp $RD/step06000.pt $RD/final.pt; chmod a-w $RD/final.pt; CK=$RD/final.pt
say "TRAINED; r15 = step 6000, sha1 $(sha1sum $CK | cut -c1-12)"
pick_gpu 6000
for b in $B/*/ /home/pasindu/hdtf_cross/*/ $T1/; do nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r15=$CK:anchor > $b/render_r15.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
nice -n 10 $SF -I $RV/motion_amp.py $T1 $ARMS > $RV/test1_motion_r15.txt 2>&1
nice -n 10 $SF -I $RV/flicker.py $T1 $ARMS > $RV/test1_flicker_r15.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $ARMS --json $RV/fvd_test1_r15.json > $RV/test1_fvd_r15.txt 2>&1 || say "FAIL fvd test1"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r15.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $ARMS --frames 100000 --json $RV/std_test1_r15.json > $RV/test1_std_r15.txt 2>&1 || say "FAIL std test1"
say "test1 done"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $ARMS --json $H/fvd_hdtf_test_r15.json > $H/hdtf_fvd_r15.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/scores_hdtf_test_r15.json > $H/hdtf_test_r15_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $ARMS --json $H/std_hdtf_test_r15.json > $H/std_hdtf_test_r15.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py /home/pasindu/hdtf_cross/* --arms gagavatar,semface,ours_r10,ours_r13,ours_r15 --json $H/cross_hdtf_test_r15.json > $H/cross_hdtf_test_r15.txt 2>&1 || say "FAIL cross"
say ALLDONE
