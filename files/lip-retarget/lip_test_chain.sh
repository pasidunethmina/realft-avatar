#!/bin/bash
# Addendum (y) passed VAL (28 Dec): final system = r15 + lip retargeting. Test scoring ONCE, then the labelled VFHQ
# second look. GAGAvatar is scored with the same corrected signal (gagavatar_lf) and without it.
# Same-signal comparisons (base gagavatar_lf) go to files/lip-retarget/, outside the scoreboard's file patterns.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; O=files/lip-retarget; V=files/vfhq-bench
R=/home/pasindu/lite_runs/realft; CK=$R/r15/final.pt
B=/home/pasindu/hdtf_bench; X=/home/pasindu/hdtf_cross; P=/home/pasindu/realvid_bench; T1=$P/test1
VB=/mnt/pasindu_drive/vfhq_bench; VX=/mnt/pasindu_drive/vfhq_cross
A=gagavatar,gagavatar_lf,ours_r15,ours_r15lf
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4
L=$O/lip_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ "$(sha1sum < $CK | cut -c1-12)" = 22c8b7512d3b ] || { say "FAIL r15 checksum"; exit 1; }
say "START: r15 + lip retargeting, test scoring once"
F="$(ls -d $B/*) $T1 $P/my_video $P/matric_comparison"
nice -n 10 $SF -I tools/lip_retarget.py $F $(ls -d $X/*) --driver-root $B > $O/retarget_test.txt 2>&1 || say "FAIL retarget"
say "retargeted: $(ls $B/*/lipfix.npz $X/*/lipfix.npz $T1/lipfix.npz $P/my_video/lipfix.npz $P/matric_comparison/lipfix.npz 2>/dev/null | wc -l) benches"
for b in $F $(ls -d $X/*); do
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner gagavatar_lf=gagavatar --refiner ours_r15lf=$CK:anchor \
    --lipfix gagavatar_lf --lipfix ours_r15lf > $b/render_lf.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
# phone clips
nice -n 10 $SF -I $RV/motion_amp.py $T1 $A > $RV/test1_motion_r15lf.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $A --json $RV/fvd_test1_r15lf.json > $RV/test1_fvd_r15lf.txt 2>&1 || say "FAIL fvd test1"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r15lf.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $A --frames 100000 --json $RV/std_test1_r15lf.json > $RV/test1_std_r15lf.txt 2>&1 || say "FAIL std test1"
for NAME in my_video matric_comparison; do b=$P/$NAME
  nice -n 10 $SF -I $RV/motion_amp.py $b $A > $RV/${NAME}_motion_r15lf.txt 2>&1
  nice -n 10 $SF -I $H/std_score.py $b --arms $A --frames 100000 --json $RV/phone_std_${NAME}_r15lf.json > $RV/${NAME}_std_r15lf.txt 2>&1 || say "FAIL std $NAME"
  nice -n 10 $SF -I tools/fvd_score.py $b --arms $A --json $RV/phone_fvd_${NAME}_r15lf.json > $RV/${NAME}_fvd_r15lf.txt 2>&1 || say "FAIL fvd $NAME"
  nice -n 10 $SF -I $M/video_check.py $b $b/clip.mp4 --skip 1 --step 1 > $RV/${NAME}_videocheck_r15lf.txt 2>&1 || say "FAIL vc $NAME"
done
say "phone clips done"
# HDTF test + cross
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --json $H/fvd_hdtf_test_r15lf.json > $H/hdtf_fvd_r15lf.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $A --json $H/scores_hdtf_test_r15lf.json > $H/hdtf_test_r15lf_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $A --json $H/std_hdtf_test_r15lf.json > $H/std_hdtf_test_r15lf.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py $X/* --arms $A --json $H/cross_hdtf_test_r15lf.json > $H/cross_hdtf_test_r15lf.txt 2>&1 || say "FAIL cross"
nice -n 10 $SF -I tools/lip_probe.py $B/* $T1 $P/my_video $P/matric_comparison --arms $A --json $O/probe_test.json > $O/probe_test.txt 2>&1 || say "FAIL probe"
say "HDTF done"
# same driving signal for both: ours_r15lf vs gagavatar_lf (features are cached, so these are quick)
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --base gagavatar_lf --json $O/same_fvd_hdtf.json > $O/same_fvd_hdtf.txt 2>&1
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $A --base gagavatar_lf --json $O/same_face_hdtf.json > $O/same_face_hdtf.txt 2>&1
nice -n 10 $SF -I $H/std_score.py $B/* --arms $A --base gagavatar_lf --json $O/same_std_hdtf.json > $O/same_std_hdtf.txt 2>&1
nice -n 10 $SF -I $H/cross_score.py $X/* --arms $A --base gagavatar_lf --json $O/same_cross_hdtf.json > $O/same_cross_hdtf.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $A --base gagavatar_lf --json $O/same_fvd_test1.json > $O/same_fvd_test1.txt 2>&1
nice -n 10 $SF -I $H/std_score.py $T1 --arms $A --base gagavatar_lf --frames 100000 --json $O/same_std_test1.json > $O/same_std_test1.txt 2>&1
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r15,ours_r15lf > $O/lip_scoreboard.txt 2>&1
say "TESTDONE"

# labelled VFHQ-Test SECOND LOOK (already used 25 Dec; never used to choose): r15, r15 + lip fix, GAGAvatar + lip fix
[ -e $V/scores_vfhq_2nd.json ] && { say "second look already scored; stop"; exit 0; }
OK=$(sed "s|^|$VB/|" $V/vfhq_clips_scored.txt)
nice -n 10 $SF -I tools/lip_retarget.py $OK $(ls -d $VX/*) --driver-root $VB > $O/retarget_vfhq.txt 2>&1 || say "FAIL retarget vfhq"
for b in $OK $(ls -d $VX/*); do
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r15=$CK:anchor --refiner gagavatar_lf=gagavatar \
    --refiner ours_r15lf=$CK:anchor --lipfix gagavatar_lf --lipfix ours_r15lf > $b/render_2nd.out 2>&1 || say "RENDER FAIL $b"; done
say "VFHQ rendered: $(ls $VB/*/renders/v/ours_r15lf.avi | wc -l) clips, $(ls $VX/*/renders/v/ours_r15lf.avi | wc -l) cross"
VA=gagavatar,semface,ours_r10,ours_r15,gagavatar_lf,ours_r15lf
nice -n 10 $SF -I $H/hdtf_score.py $OK --arms $VA --json $V/scores_vfhq_2nd.json > $V/vfhq_2nd_face_report.txt 2>&1 || say "FAIL vfhq face"
nice -n 10 $SF -I tools/fvd_score.py $OK --arms $VA --json $V/fvdfid_vfhq_2nd.json > $V/vfhq_2nd_fvdfid.txt 2>&1 || say "FAIL vfhq fvd"
nice -n 10 $SF -I $H/std_score.py $OK --arms $VA --json $V/std_vfhq_2nd.json > $V/vfhq_2nd_std_report.txt 2>&1 || say "FAIL vfhq std"
nice -n 10 $SF -I $H/cross_score.py $VX/* --hdtf $VB --arms $VA --json $V/cross_vfhq_2nd.json > $V/vfhq_2nd_cross_report.txt 2>&1 || say "FAIL vfhq cross"
nice -n 10 $SF -I tools/lip_probe.py $OK --arms $VA --json $O/probe_vfhq_2nd.json > $O/probe_vfhq_2nd.txt 2>&1 || say "FAIL vfhq probe"
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r15,ours_r15lf > $O/final_scoreboard.txt 2>&1
say ALLDONE
