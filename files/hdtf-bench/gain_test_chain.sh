#!/bin/bash
# r15 + expression gain G (FINAL_PROTOCOL addendum (p)), only if the VAL rule keeps a gain: usage  G=1.3 bash gain_test_chain.sh
# ours_r15g = r15 with gain G; gagavatar_g = GAGAvatar with the same gain (fairness row, its own files, not on the scoreboard).
cd "/home/pasindu/Lightweight model"; H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; B=/home/pasindu/hdtf_bench
T1=/home/pasindu/realvid_bench/test1; CK=/home/pasindu/lite_runs/realft/r15/final.pt; : ${G:?set G}
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; L=$H/gain_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
ARMS=gagavatar,semface,ours_r15,ours_r15g; FAIR=gagavatar,gagavatar_g,ours_r15,ours_r15g
say "START G=$G (r15 sha1 $(sha1sum $CK | cut -c1-12))"
for b in $B/*/ /home/pasindu/hdtf_cross/*/ $T1/; do nice -n 10 $SF -I $M/render.py $b --calib photo --models "" \
   --refiner ours_r15g=$CK:anchor --refiner gagavatar_g=gagavatar --gain ours_r15g=$G --gain gagavatar_g=$G > $b/render_r15g.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
nice -n 10 $SF -I $RV/motion_amp.py $T1 $FAIR > $RV/test1_motion_r15g.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $ARMS --json $RV/fvd_test1_r15g.json > $RV/test1_fvd_r15g.txt 2>&1 || say "FAIL fvd test1"
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $FAIR --base gagavatar_g --json $RV/fair_test1_fvd_gain.json > $RV/fair_test1_fvd_gain.txt 2>&1 || say "FAIL fair fvd test1"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r15g.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $ARMS --frames 100000 --json $RV/std_test1_r15g.json > $RV/test1_std_r15g.txt 2>&1 || say "FAIL std test1"
say "test1 done"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $ARMS --json $H/fvd_hdtf_test_r15g.json > $H/hdtf_fvd_r15g.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $FAIR --base gagavatar_g --json $H/fair_hdtf_fvd_gain.json > $H/fair_hdtf_fvd_gain.txt 2>&1 || say "FAIL fair fvd hdtf"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/scores_hdtf_test_r15g.json > $H/hdtf_test_r15g_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $ARMS --json $H/std_hdtf_test_r15g.json > $H/std_hdtf_test_r15g.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py /home/pasindu/hdtf_cross/* --arms gagavatar,semface,ours_r15,ours_r15g --json $H/cross_hdtf_test_r15g.json > $H/cross_hdtf_test_r15g.txt 2>&1 || say "FAIL cross"
say ALLDONE
