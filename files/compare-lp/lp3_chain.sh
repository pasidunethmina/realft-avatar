#!/bin/bash
# Three-way comparison asked by the user 29 Dec 2026: ours (final r23a + lip fix + eye fix) vs GAGAvatar vs LivePortrait,
# same test sets and scorers as the r23a test pass. LivePortrait: tools/lp_render.py --matte (self: absolute motion;
# cross: its default relative motion), background matted as std_score.py mattes the real frames. VFHQ is a used set:
# labelled second look. Nothing here chooses a model.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; O=files/compare-lp; V=files/vfhq-bench
B=/home/pasindu/hdtf_bench; X=/home/pasindu/hdtf_cross; P=/home/pasindu/realvid_bench; T1=$P/test1
VB=/mnt/pasindu_drive/vfhq_bench; VX=/mnt/pasindu_drive/vfhq_cross
A=gagavatar,ours_r23ale,liveportrait
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/lp3_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
say "START: LivePortrait renders + three-way scoring"
OK=$(sed "s|^|$VB/|" $V/vfhq_clips_scored.txt)
lp(){ g=$1; shift; CUDA_VISIBLE_DEVICES=$g nice -n 10 $SF -I tools/lp_render.py "$@" --matte; }
( lp 0 $B/* > $O/lp_render_hdtf.txt 2>&1 || say "FAIL lp hdtf"
  lp 0 $OK > $O/lp_render_vfhq.txt 2>&1 || say "FAIL lp vfhq" ) &
( lp 1 $T1 $P/my_video $P/matric_comparison > $O/lp_render_phone.txt 2>&1 || say "FAIL lp phone"
  lp 1 $X/* --driver-root $B > $O/lp_render_cross.txt 2>&1 || say "FAIL lp cross"
  lp 1 $VX/* --driver-root $VB > $O/lp_render_vfhq_cross.txt 2>&1 || say "FAIL lp vfhq cross" ) &
wait
n=$(ls $B/*/renders/v/liveportrait.avi $X/*/renders/v/liveportrait.avi $T1/renders/v/liveportrait.avi \
     $P/my_video/renders/v/liveportrait.avi $P/matric_comparison/renders/v/liveportrait.avi 2>/dev/null | wc -l)
say "rendered $n of 43 test, $(ls $VB/*/renders/v/liveportrait.avi 2>/dev/null | wc -l) VFHQ, $(ls $VX/*/renders/v/liveportrait.avi 2>/dev/null | wc -l) VFHQ cross"
[ $n -eq 43 ] || { say "FAIL renders incomplete"; exit 1; }
(
export CUDA_VISIBLE_DEVICES=0
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --json $H/fvd_hdtf_test_lp3.json > $O/hdtf_fvd.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $A --json $RV/fvd_test1_lp3.json > $O/test1_fvd.txt 2>&1 || say "FAIL fvd test1"
for NAME in my_video matric_comparison; do
  nice -n 10 $SF -I tools/fvd_score.py $P/$NAME --arms $A --json $O/fvd_${NAME}.json > $O/${NAME}_fvd.txt 2>&1 || say "FAIL fvd $NAME"; done
nice -n 10 $SF -I tools/fvd_score.py $OK --arms $A --json $V/fvdfid_vfhq_2nd_lp3.json > $O/vfhq_2nd_fvdfid.txt 2>&1 || say "FAIL vfhq fvd"
say "video realism done"
nice -n 10 $SF -I $H/hdtf_score.py $OK --arms $A --json $V/scores_vfhq_2nd_lp3.json > $O/vfhq_2nd_face.txt 2>&1 || say "FAIL vfhq face"
nice -n 10 $SF -I $H/std_score.py $OK --arms $A --json $V/std_vfhq_2nd_lp3.json > $O/vfhq_2nd_std.txt 2>&1 || say "FAIL vfhq std"
nice -n 10 $SF -I $H/cross_score.py $VX/* --hdtf $VB --arms $A --json $V/cross_vfhq_2nd_lp3.json > $O/vfhq_2nd_cross.txt 2>&1 || say "FAIL vfhq cross"
nice -n 10 $SF -I tools/lip_probe.py $OK --arms $A --json $O/vfhq_probe.json > $O/vfhq_probe.txt 2>&1 || say "FAIL vfhq probe"
nice -n 10 $SF -I tools/mouth_score.py $OK --arms $A --json $O/vfhq_mouth.json > $O/vfhq_mouth.txt 2>&1 || say "FAIL vfhq mouth"
say "VFHQ done"
) &
(
export CUDA_VISIBLE_DEVICES=1
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $A --json $H/scores_hdtf_test_lp3.json > $O/hdtf_face.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $A --json $H/std_hdtf_test_lp3.json > $O/hdtf_std.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py $X/* --arms $A --json $H/cross_hdtf_test_lp3.json > $O/hdtf_cross.txt 2>&1 || say "FAIL cross"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_lp3.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $A --frames 100000 --json $RV/std_test1_lp3.json > $O/test1_std.txt 2>&1 || say "FAIL std test1"
for NAME in my_video matric_comparison; do b=$P/$NAME
  nice -n 10 $SF -I $H/std_score.py $b --arms $A --frames 100000 --json $O/std_${NAME}.json > $O/${NAME}_std.txt 2>&1 || say "FAIL std $NAME"
  nice -n 10 $SF -I $M/video_check.py $b $b/clip.mp4 --skip 1 --step 1 > $O/${NAME}_videocheck.txt 2>&1 || say "FAIL vc $NAME"; done
nice -n 10 $SF -I tools/lip_probe.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/test_probe.json > $O/test_probe.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I tools/mouth_score.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/test_mouth.json \
  --grid $O/test_mouth_grid.jpg > $O/test_mouth.txt 2>&1 || say "FAIL mouth"
say "test face, standard, cross, motion, mouth done"
) &
wait
python3 tools/scoreboard.py --models ours_r23ale,liveportrait > $O/lp3_scoreboard.txt 2>&1
say ALLDONE
