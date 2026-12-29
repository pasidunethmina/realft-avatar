#!/bin/bash
# Addendum (z7), deviation decided by the user 29 Dec: test pass + labelled VFHQ second look for r23a (+ lip fix + eye fix).
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; O=files/mouth; V=files/vfhq-bench
CK=/home/pasindu/lite_runs/realft/r23a/final.pt
B=/home/pasindu/hdtf_bench; X=/home/pasindu/hdtf_cross; P=/home/pasindu/realvid_bench; T1=$P/test1
VB=/mnt/pasindu_drive/vfhq_bench; VX=/mnt/pasindu_drive/vfhq_cross
A=gagavatar,ours_r20alf,ours_r23ale
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/r23a_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ "$(sha1sum < $CK | cut -c1-12)" = 1f6a593270b5 ] || { say "FAIL r23a checksum"; exit 1; }
say "START: r23a test pass + VFHQ second look (deviation, labelled)"
OK=$(sed "s|^|$VB/|" $V/vfhq_clips_scored.txt)
# 1. sender eye fix for every test bench (cross benches read the driver's clip)
ef(){ CUDA_VISIBLE_DEVICES=$1 nice -n 10 $SF -I tools/eye_retarget.py "${@:3}" > $O/$2 2>&1 || say "FAIL eyefix $2"; }
ef 0 eyefix_test_hdtf.txt $B/* &
ef 1 eyefix_test_cross.txt $X/* $T1 $P/my_video $P/matric_comparison --driver-root $B &
ef 0 eyefix_vfhq.txt $OK &
ef 1 eyefix_vfhq_cross.txt $VX/* --driver-root $VB &
wait
n=$(ls $B/*/eyefix.npz $X/*/eyefix.npz $T1/eyefix.npz $P/my_video/eyefix.npz $P/matric_comparison/eyefix.npz 2>/dev/null | wc -l)
say "eye fix: $n of 43 test benches, $(ls $VB/*/eyefix.npz 2>/dev/null | wc -l) VFHQ, $(ls $VX/*/eyefix.npz 2>/dev/null | wc -l) VFHQ cross"
[ $n -eq 43 ] || { say "FAIL eye fix incomplete"; exit 1; }
# 2. render
rend(){ CUDA_VISIBLE_DEVICES=$1 nice -n 10 $SF -I $M/render.py $2 --calib photo --models "" \
          --refiner ours_r23ale=$CK:anchor --lipfix ours_r23ale --eyefix ours_r23ale > $2/render_r23a.out 2>&1 || say "RENDER FAIL $2"; }
( for b in $(ls -d $B/*) $OK; do rend 0 $b; done ) &
( for b in $T1 $P/my_video $P/matric_comparison $(ls -d $X/*) $(ls -d $VX/*); do rend 1 $b; done ) &
wait
n=$(ls $B/*/renders/v/ours_r23ale.avi $X/*/renders/v/ours_r23ale.avi $T1/renders/v/ours_r23ale.avi \
     $P/my_video/renders/v/ours_r23ale.avi $P/matric_comparison/renders/v/ours_r23ale.avi 2>/dev/null | wc -l)
say "rendered $n of 43 test, $(ls $VB/*/renders/v/ours_r23ale.avi | wc -l) VFHQ, $(ls $VX/*/renders/v/ours_r23ale.avi | wc -l) VFHQ cross"
# 3. score: GPU 0 video realism (test + VFHQ), GPU 1 face/standard/cross/motion/mouth (test), GPU 0 VFHQ face/std/cross
(
export CUDA_VISIBLE_DEVICES=0
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --json $H/fvd_hdtf_test_r23a.json > $H/hdtf_fvd_r23a.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $A --json $RV/fvd_test1_r23a.json > $RV/test1_fvd_r23a.txt 2>&1 || say "FAIL fvd test1"
for NAME in my_video matric_comparison; do
  nice -n 10 $SF -I tools/fvd_score.py $P/$NAME --arms $A --json $RV/phone_fvd_${NAME}_r23a.json > $RV/${NAME}_fvd_r23a.txt 2>&1 || say "FAIL fvd $NAME"; done
nice -n 10 $SF -I tools/fvd_score.py $OK --arms $A --json $V/fvdfid_vfhq_2nd_r23a.json > $V/vfhq_2nd_fvdfid_r23a.txt 2>&1 || say "FAIL vfhq fvd"
say "video realism done"
) &
(
export CUDA_VISIBLE_DEVICES=1
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $A --json $H/scores_hdtf_test_r23a.json > $H/hdtf_test_r23a_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $A --json $H/std_hdtf_test_r23a.json > $H/std_hdtf_test_r23a.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py $X/* --arms $A --json $H/cross_hdtf_test_r23a.json > $H/cross_hdtf_test_r23a.txt 2>&1 || say "FAIL cross"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r23a.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $A --frames 100000 --json $RV/std_test1_r23a.json > $RV/test1_std_r23a.txt 2>&1 || say "FAIL std test1"
for NAME in my_video matric_comparison; do b=$P/$NAME
  nice -n 10 $SF -I $H/std_score.py $b --arms $A --frames 100000 --json $RV/phone_std_${NAME}_r23a.json > $RV/${NAME}_std_r23a.txt 2>&1 || say "FAIL std $NAME"
  nice -n 10 $SF -I $M/video_check.py $b $b/clip.mp4 --skip 1 --step 1 > $RV/${NAME}_videocheck_r23a.txt 2>&1 || say "FAIL vc $NAME"; done
nice -n 10 $SF -I tools/lip_probe.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/test_probe_r23a.json > $O/test_probe_r23a.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I tools/mouth_score.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/test_mouth_r23a.json \
  --grid $O/test_mouth_r23a_grid.jpg > $O/test_mouth_r23a.txt 2>&1 || say "FAIL mouth"
say "test face, standard, cross, motion, mouth done"
) &
(
export CUDA_VISIBLE_DEVICES=0
nice -n 10 $SF -I $H/hdtf_score.py $OK --arms $A --json $V/scores_vfhq_2nd_r23a.json > $V/vfhq_2nd_face_r23a.txt 2>&1 || say "FAIL vfhq face"
nice -n 10 $SF -I $H/std_score.py $OK --arms $A --json $V/std_vfhq_2nd_r23a.json > $V/vfhq_2nd_std_r23a.txt 2>&1 || say "FAIL vfhq std"
nice -n 10 $SF -I $H/cross_score.py $VX/* --hdtf $VB --arms $A --json $V/cross_vfhq_2nd_r23a.json > $V/vfhq_2nd_cross_r23a.txt 2>&1 || say "FAIL vfhq cross"
nice -n 10 $SF -I tools/lip_probe.py $OK --arms $A --json $O/vfhq_probe_r23a.json > $O/vfhq_probe_r23a.txt 2>&1 || say "FAIL vfhq probe"
nice -n 10 $SF -I tools/mouth_score.py $OK --arms $A --json $O/vfhq_mouth_r23a.json > $O/vfhq_mouth_r23a.txt 2>&1 || say "FAIL vfhq mouth"
say "VFHQ face, standard, cross, motion, mouth done"
) &
wait
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r20alf,ours_r23ale > $O/r23a_scoreboard.txt 2>&1
say ALLDONE
