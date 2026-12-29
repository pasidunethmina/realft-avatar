#!/bin/bash
# Deviation approved by the user 28 Dec: one test pass for r20a (failed VAL rule (a) of addendum z3 on mouth LPIPS only).
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; O=files/mouth
CK=/home/pasindu/lite_runs/realft/r20a/final.pt
B=/home/pasindu/hdtf_bench; X=/home/pasindu/hdtf_cross; P=/home/pasindu/realvid_bench; T1=$P/test1
A=gagavatar,ours_r15lf,ours_r20alf
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/r20a_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ "$(sha1sum < $CK | cut -c1-12)" = 178408d155c7 ] || { say "FAIL r20a checksum"; exit 1; }
say "START: r20a test pass (deviation, labelled)"
rend(){ CUDA_VISIBLE_DEVICES=$1 nice -n 10 $SF -I $M/render.py $2 --calib photo --models "" \
          --refiner ours_r20alf=$CK:anchor --lipfix ours_r20alf > $2/render_r20a.out 2>&1 || say "RENDER FAIL $2"; }
( for b in $(ls -d $B/*); do rend 0 $b; done ) &
( for b in $T1 $P/my_video $P/matric_comparison $(ls -d $X/*); do rend 1 $b; done ) &
wait
n=$(ls $B/*/renders/v/ours_r20alf.avi $X/*/renders/v/ours_r20alf.avi $T1/renders/v/ours_r20alf.avi \
     $P/my_video/renders/v/ours_r20alf.avi $P/matric_comparison/renders/v/ours_r20alf.avi 2>/dev/null | wc -l)
say "rendered $n of 43"
# GPU 0: video realism; GPU 1: face, standard, cross, motion, mouth
(
export CUDA_VISIBLE_DEVICES=0
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --json $H/fvd_hdtf_test_r20a.json > $H/hdtf_fvd_r20a.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $A --json $RV/fvd_test1_r20a.json > $RV/test1_fvd_r20a.txt 2>&1 || say "FAIL fvd test1"
for NAME in my_video matric_comparison; do
  nice -n 10 $SF -I tools/fvd_score.py $P/$NAME --arms $A --json $RV/phone_fvd_${NAME}_r20a.json > $RV/${NAME}_fvd_r20a.txt 2>&1 || say "FAIL fvd $NAME"; done
say "video realism done"
) &
(
export CUDA_VISIBLE_DEVICES=1
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $A --json $H/scores_hdtf_test_r20a.json > $H/hdtf_test_r20a_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $A --json $H/std_hdtf_test_r20a.json > $H/std_hdtf_test_r20a.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py $X/* --arms $A --json $H/cross_hdtf_test_r20a.json > $H/cross_hdtf_test_r20a.txt 2>&1 || say "FAIL cross"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r20a.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $A --frames 100000 --json $RV/std_test1_r20a.json > $RV/test1_std_r20a.txt 2>&1 || say "FAIL std test1"
for NAME in my_video matric_comparison; do b=$P/$NAME
  nice -n 10 $SF -I $H/std_score.py $b --arms $A --frames 100000 --json $RV/phone_std_${NAME}_r20a.json > $RV/${NAME}_std_r20a.txt 2>&1 || say "FAIL std $NAME"
  nice -n 10 $SF -I $M/video_check.py $b $b/clip.mp4 --skip 1 --step 1 > $RV/${NAME}_videocheck_r20a.txt 2>&1 || say "FAIL vc $NAME"; done
nice -n 10 $SF -I tools/lip_probe.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/test_probe_r20a.json > $O/test_probe_r20a.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I tools/mouth_score.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/test_mouth_r20a.json \
  --grid $O/test_mouth_r20a_grid.jpg > $O/test_mouth_r20a.txt 2>&1 || say "FAIL mouth"
say "face, standard, cross, motion, mouth done"
) &
wait
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r15lf,ours_r20alf > $O/r20a_scoreboard.txt 2>&1
say TESTDONE
