#!/bin/bash
# Addendum (z11): test pass + labelled VFHQ second look for the brows-as-today expression fit (ours_r23axb). Written before any result.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; O=files/exprfit; V=files/vfhq-bench
CK=/home/pasindu/lite_runs/realft/r23a/final.pt
B=/home/pasindu/hdtf_bench; X=/home/pasindu/hdtf_cross; P=/home/pasindu/realvid_bench; T1=$P/test1
VB=/mnt/pasindu_drive/vfhq_bench; VX=/mnt/pasindu_drive/vfhq_cross
A=gagavatar,ours_r23ale,ours_r23axb
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/xb_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ "$(sha1sum < $CK | cut -c1-12)" = 1f6a593270b5 ] || { say "FAIL r23a checksum"; exit 1; }
say "START: z11 test pass of ours_r23axb + VFHQ second look (labelled)"
OK=$(sed "s|^|$VB/|" $V/vfhq_clips_scored.txt)
# 1. expression fit (brows left as today) for every test bench; cross benches read the driver's clip
xf(){ CUDA_VISIBLE_DEVICES=$1 nice -n 10 $SF -I tools/expr_fit.py "${@:3}" --eyefix --w-brow 0 --out exprfit_b0.npz > $O/$2 2>&1 || say "FAIL fit $2"; }
xf 0 fit_test_hdtf.txt $B/* &
xf 1 fit_test_cross.txt $X/* $T1 $P/my_video $P/matric_comparison --driver-root $B &
xf 0 fit_vfhq.txt $OK &
xf 1 fit_vfhq_cross.txt $VX/* --driver-root $VB &
wait
n=$(ls $B/*/exprfit_b0.npz $X/*/exprfit_b0.npz $T1/exprfit_b0.npz $P/my_video/exprfit_b0.npz $P/matric_comparison/exprfit_b0.npz 2>/dev/null | wc -l)
say "fit: $n of 43 test benches, $(ls $VB/*/exprfit_b0.npz 2>/dev/null | wc -l) VFHQ, $(ls $VX/*/exprfit_b0.npz 2>/dev/null | wc -l) VFHQ cross"
[ $n -eq 43 ] || { say "FAIL fit incomplete"; exit 1; }
# 2. render
rend(){ CUDA_VISIBLE_DEVICES=$1 nice -n 10 $SF -I $M/render.py $2 --calib photo --models "" \
          --refiner ours_r23axb=$CK:anchor --exprfit ours_r23axb=exprfit_b0.npz > $2/render_xb.out 2>&1 || say "RENDER FAIL $2"; }
( for b in $(ls -d $B/*) $OK; do rend 0 $b; done ) &
( for b in $T1 $P/my_video $P/matric_comparison $(ls -d $X/*) $(ls -d $VX/*); do rend 1 $b; done ) &
wait
n=$(ls $B/*/renders/v/ours_r23axb.avi $X/*/renders/v/ours_r23axb.avi $T1/renders/v/ours_r23axb.avi \
     $P/my_video/renders/v/ours_r23axb.avi $P/matric_comparison/renders/v/ours_r23axb.avi 2>/dev/null | wc -l)
say "rendered $n of 43 test, $(ls $VB/*/renders/v/ours_r23axb.avi | wc -l) VFHQ, $(ls $VX/*/renders/v/ours_r23axb.avi | wc -l) VFHQ cross"
# 3. score
(
export CUDA_VISIBLE_DEVICES=0
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --json $H/fvd_hdtf_test_xb.json > $H/hdtf_fvd_xb.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $A --json $RV/fvd_test1_xb.json > $RV/test1_fvd_xb.txt 2>&1 || say "FAIL fvd test1"
for NAME in my_video matric_comparison; do
  nice -n 10 $SF -I tools/fvd_score.py $P/$NAME --arms $A --json $RV/phone_fvd_${NAME}_xb.json > $RV/${NAME}_fvd_xb.txt 2>&1 || say "FAIL fvd $NAME"; done
nice -n 10 $SF -I tools/fvd_score.py $OK --arms $A --json $V/fvdfid_vfhq_2nd_xb.json > $V/vfhq_2nd_fvdfid_xb.txt 2>&1 || say "FAIL vfhq fvd"
say "video realism done"
) &
(
export CUDA_VISIBLE_DEVICES=1
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $A --json $H/scores_hdtf_test_xb.json > $H/hdtf_test_xb_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $A --json $H/std_hdtf_test_xb.json > $H/std_hdtf_test_xb.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py $X/* --arms $A --json $H/cross_hdtf_test_xb.json > $H/cross_hdtf_test_xb.txt 2>&1 || say "FAIL cross"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_xb.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $A --frames 100000 --json $RV/std_test1_xb.json > $RV/test1_std_xb.txt 2>&1 || say "FAIL std test1"
for NAME in my_video matric_comparison; do b=$P/$NAME
  nice -n 10 $SF -I $H/std_score.py $b --arms $A --frames 100000 --json $RV/phone_std_${NAME}_xb.json > $RV/${NAME}_std_xb.txt 2>&1 || say "FAIL std $NAME"
  nice -n 10 $SF -I $M/video_check.py $b $b/clip.mp4 --skip 1 --step 1 > $RV/${NAME}_videocheck_xb.txt 2>&1 || say "FAIL vc $NAME"; done
nice -n 10 $SF -I tools/lip_probe.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/xb_test_probe.json > $O/xb_test_probe.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I tools/mouth_score.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/xb_test_mouth.json \
  --grid $O/xb_test_mouth_grid.jpg > $O/xb_test_mouth.txt 2>&1 || say "FAIL mouth"
say "test face, standard, cross, motion, mouth done"
) &
(
export CUDA_VISIBLE_DEVICES=0
nice -n 10 $SF -I $H/hdtf_score.py $OK --arms $A --json $V/scores_vfhq_2nd_xb.json > $V/vfhq_2nd_face_xb.txt 2>&1 || say "FAIL vfhq face"
nice -n 10 $SF -I $H/std_score.py $OK --arms $A --json $V/std_vfhq_2nd_xb.json > $V/vfhq_2nd_std_xb.txt 2>&1 || say "FAIL vfhq std"
nice -n 10 $SF -I $H/cross_score.py $VX/* --hdtf $VB --arms $A --json $V/cross_vfhq_2nd_xb.json > $V/vfhq_2nd_cross_xb.txt 2>&1 || say "FAIL vfhq cross"
nice -n 10 $SF -I tools/lip_probe.py $OK --arms $A --json $O/xb_vfhq_probe.json > $O/xb_vfhq_probe.txt 2>&1 || say "FAIL vfhq probe"
nice -n 10 $SF -I tools/mouth_score.py $OK --arms $A --json $O/xb_vfhq_mouth.json > $O/xb_vfhq_mouth.txt 2>&1 || say "FAIL vfhq mouth"
say "VFHQ face, standard, cross, motion, mouth done"
) &
wait
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r23ale,ours_r23axb > $O/xb_test_scoreboard.txt 2>&1
say ALLDONE
