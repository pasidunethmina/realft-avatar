#!/bin/bash
# Addendum (y) VAL: render r15, r18 and GAGAvatar with lip retargeting (_lf) on my_video2 + 4 HDTF VAL speakers; score.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; M=files/multiview-bench; H=files/hdtf-bench; O=files/lip-retarget
R=/home/pasindu/lite_runs/realft; V2=/home/pasindu/realvid_bench/my_video2; BV=/home/pasindu/hdtf_bench_val
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4
L=$O/lip_val_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
say START
for b in $V2 $BV/*; do
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner gagavatar_lf=gagavatar \
    --refiner ours_r15lf=$R/r15/final.pt:anchor --refiner ours_r18lf=$R/r18/final.pt:anchor \
    --lipfix gagavatar_lf --lipfix ours_r15lf --lipfix ours_r18lf > $b/render_lf.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
A=gagavatar,gagavatar_lf,ours_r15,ours_r15lf,ours_r18,ours_r18lf
nice -n 10 $SF -I tools/lip_probe.py $V2 $BV/* --arms $A --json $O/probe_lf_val.json > $O/probe_lf_val.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I $H/hdtf_score.py $BV/* --arms $A --json $O/val_face_lf.json > $O/val_face_lf.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I tools/fvd_score.py $BV/* --arms $A --json $O/val_fvd_lf.json > $O/val_fvd_lf.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $A --json $O/phone_fvd_lf.json > $O/phone_fvd_lf.txt 2>&1 || say "FAIL fvd phone"
nice -n 10 $SF -I $H/std_score.py $V2 --arms $A --frames 100000 --json $O/phone_std_lf.json > $O/phone_std_lf.txt 2>&1 || say "FAIL std phone"
say ALLDONE
