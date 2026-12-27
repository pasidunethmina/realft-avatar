#!/bin/bash
# Jaw-gain test on the 4 HDTF VAL speakers (FINAL_PROTOCOL addendum (q)). No training. GPU 1 (GPU 0 busy with gain_test_chain).
cd "/home/pasindu/Lightweight model"; H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; B=/home/pasindu/hdtf_bench_val
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; CK=/home/pasindu/lite_runs/realft/r15/final.pt
L=$H/jaw_val_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
ARMS=gagavatar,ours_r15,ours_r15_g130,ours_r15_j16,ours_r15_j20
say "START (r15 sha1 $(sha1sum $CK | cut -c1-12))"
for b in $B/*/; do s=$(basename $b)
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r15_j16=$CK:anchor --refiner ours_r15_j20=$CK:anchor \
     --gain ours_r15_j16=1.3,1.6 --gain ours_r15_j20=1.3,2.0 > $b/render_jaw.out 2>&1 || { say "RENDER FAIL $s"; continue; }
  say "rendered $s"; done
for b in $B/*/; do nice -n 10 $SF -I $RV/motion_amp.py $b $ARMS; done > $H/jaw_val_motion.txt 2>&1
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/jaw_val_face.json > $H/jaw_val_face.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I tools/fvd_score.py $B/* --arms $ARMS --json $H/jaw_val_fvd.json > $H/jaw_val_fvd.txt 2>&1 || say "FAIL fvd"
say ALLDONE
