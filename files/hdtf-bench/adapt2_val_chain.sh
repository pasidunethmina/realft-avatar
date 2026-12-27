#!/bin/bash
# Enrolment-time adaptation on VAL (FINAL_PROTOCOL addendum (t)): 4 HDTF VAL speakers + phone VAL my_video2. No training.
cd "/home/pasindu/Lightweight model"; H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; B=/home/pasindu/hdtf_bench_val
V2=/home/pasindu/realvid_bench/my_video2; VP=$RV/val_phone
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; CK=/home/pasindu/lite_runs/realft/r15/final.pt
L=$H/adapt2_val_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
ARMS=gagavatar,ours_r15,ours_r15pc,ours_r15ak; PARMS=gagavatar,semface,ours_r15,ours_r15pc,ours_r15ak
say "START (r15 sha1 $(sha1sum $CK | cut -c1-12))"
for b in $V2/ $B/*/; do
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r15pc=$CK:anchor --refiner ours_r15ak=$CK:anchor \
     --photo-colour ours_r15pc --adapt ours_r15ak=200:10 > $b/render_adapt2.out 2>&1 || { say "RENDER FAIL $b"; continue; }
  say "rendered $b $(grep -c 'adapted in' $b/render_adapt2.out) adaptations, $(grep 'adapted in' $b/render_adapt2.out | tr '\n' ' ')"; done
nice -n 10 $SF -I $RV/motion_amp.py $V2 $PARMS > $VP/motion_adapt2.txt 2>&1
nice -n 10 $SF -I $H/std_score.py $V2 --arms $PARMS --frames 100000 --json $VP/std_adapt2.json > $VP/std_adapt2.txt 2>&1 || say "FAIL std phone"
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $PARMS --json $VP/fvd_adapt2.json > $VP/fvd_adapt2.txt 2>&1 || say "FAIL fvd phone"
say "phone VAL done"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/adapt2_val_face.json > $H/adapt2_val_face.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I tools/fvd_score.py $B/* --arms $ARMS --json $H/adapt2_val_fvd.json > $H/adapt2_val_fvd.txt 2>&1 || say "FAIL fvd"
say ALLDONE
