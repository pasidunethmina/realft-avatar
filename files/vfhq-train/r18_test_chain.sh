#!/usr/bin/env bash
# r18 TEST scoring, run once and only if r18 passed the VAL rule of FINAL_PROTOCOL addendum (x):
# HDTF test (20 speakers) + cross-reenactment, phone test clips test1, my_video, matric_comparison.
# Same renders, scorers and arms as r15's chain (files/hdtf-bench/r15_chain.sh, files/realvid/phone_test_chain.sh).
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; VT=files/vfhq-train; R=/home/pasindu/lite_runs/realft
B=/home/pasindu/hdtf_bench; X=/home/pasindu/hdtf_cross; P=/home/pasindu/realvid_bench; T1=$P/test1
ARMS=gagavatar,semface,ours_r10,ours_r13,ours_r15,ours_r18; PARMS=gagavatar,semface,ours_r15,ours_r18
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4
L=$VT/r18_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
CK=$R/r18/final.pt; [ -e $CK ] || { say "no r18/final.pt"; exit 1; }
say "START, r18 sha1 $(sha1sum $CK | cut -c1-12)"
for b in $B/*/ $X/*/ $T1/ $P/my_video/ $P/matric_comparison/; do
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r18=$CK:anchor > $b/render_r18.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
nice -n 10 $SF -I $RV/motion_amp.py $T1 $ARMS > $RV/test1_motion_r18.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $ARMS --json $RV/fvd_test1_r18.json > $RV/test1_fvd_r18.txt 2>&1 || say "FAIL fvd test1"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r18.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $ARMS --frames 100000 --json $RV/std_test1_r18.json > $RV/test1_std_r18.txt 2>&1 || say "FAIL std test1"
say "test1 done"
for NAME in my_video matric_comparison; do b=$P/$NAME
  nice -n 10 $SF -I $RV/motion_amp.py $b $PARMS > $RV/${NAME}_motion_r18.txt 2>&1
  nice -n 10 $SF -I $H/std_score.py $b --arms $PARMS --frames 100000 --json $RV/phone_std_${NAME}_r18.json > $RV/${NAME}_std_r18.txt 2>&1 || say "FAIL std $NAME"
  nice -n 10 $SF -I tools/fvd_score.py $b --arms $PARMS --json $RV/phone_fvd_${NAME}_r18.json > $RV/${NAME}_fvd_r18.txt 2>&1 || say "FAIL fvd $NAME"
  nice -n 10 $SF -I $M/video_check.py $b $b/clip.mp4 --skip 1 --step 1 > $RV/${NAME}_videocheck_r18.txt 2>&1 || say "FAIL vc $NAME"
done
say "other phone clips done"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $ARMS --json $H/fvd_hdtf_test_r18.json > $H/hdtf_fvd_r18.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/scores_hdtf_test_r18.json > $H/hdtf_test_r18_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $ARMS --json $H/std_hdtf_test_r18.json > $H/std_hdtf_test_r18.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py $X/* --arms $ARMS --json $H/cross_hdtf_test_r18.json > $H/cross_hdtf_test_r18.txt 2>&1 || say "FAIL cross"
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r15,ours_r18 > $VT/r18_scoreboard.txt 2>&1
say ALLDONE
