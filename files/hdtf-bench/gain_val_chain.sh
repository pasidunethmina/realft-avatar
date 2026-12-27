#!/bin/bash
# Expression-gain test on the 4 HDTF VAL speakers (FINAL_PROTOCOL addendum (p)). No training.
cd "/home/pasindu/Lightweight model"; H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; B=/home/pasindu/hdtf_bench_val
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; CK=/home/pasindu/lite_runs/realft/r15/final.pt
L=$H/gain_val_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
ARMS=gagavatar,ours_r15,ours_r15_g115,ours_r15_g130,ours_r15_g150
say "START (r15 sha1 $(sha1sum $CK | cut -c1-12))"
(cd $H && SET=val nice -n 10 $SF make_bench.py $B > make_bench_val2.log 2>&1) || { say "BENCH FAIL"; exit 1; }
say "benches: $(ls $B | tr '\n' ' ')"
for b in $B/*/; do s=$(basename $b)
  [ -s $b/drive.npz ] || nice -n 10 $SF tools/video_to_kp.py --video $b/clip.mp4 --track-ref video --ref-frame 0 --out $b/drive.npz --no-smooth > $b/track.out 2>&1 || { say "TRACK FAIL $s"; continue; }
  nice -n 10 $SF -I $M/render.py $b --calib photo --models gagavatar --refiner ours_r15=$CK:anchor \
     --refiner ours_r15_g115=$CK:anchor --refiner ours_r15_g130=$CK:anchor --refiner ours_r15_g150=$CK:anchor \
     --gain ours_r15_g115=1.15 --gain ours_r15_g130=1.3 --gain ours_r15_g150=1.5 > $b/render_gain.out 2>&1 || { say "RENDER FAIL $s"; continue; }
  say "rendered $s"; done
for b in $B/*/; do nice -n 10 $SF -I $RV/motion_amp.py $b $ARMS; done > $H/gain_val_motion.txt 2>&1
say "motion done"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/gain_val_face.json > $H/gain_val_face.txt 2>&1 || say "FAIL face"
say "face done"
nice -n 10 $SF -I tools/fvd_score.py $B/* --arms $ARMS --json $H/gain_val_fvd.json > $H/gain_val_fvd.txt 2>&1 || say "FAIL fvd"
say ALLDONE
