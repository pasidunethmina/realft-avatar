#!/bin/bash
# r15 + expression gain G (FINAL_PROTOCOL addendum (p)), only if the VAL rule keeps a gain: usage  G=1.3,2.0 bash jaw_test_chain.sh (addendum (q))
# ours_r15j = r15 with gain G; gagavatar_j = GAGAvatar with the same gain (fairness row, its own files, not on the scoreboard).
cd "/home/pasindu/Lightweight model"; H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; B=/home/pasindu/hdtf_bench
T1=/home/pasindu/realvid_bench/test1; CK=/home/pasindu/lite_runs/realft/r15/final.pt; : ${G:?set G}
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; L=$H/jaw_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
ARMS=gagavatar,semface,ours_r15,ours_r15j; FAIR=gagavatar,gagavatar_j,ours_r15,ours_r15j
say "START G=$G (r15 sha1 $(sha1sum $CK | cut -c1-12))"
for b in $B/*/ $T1/ /home/pasindu/realvid_bench/my_video2/; do nice -n 10 $SF -I $M/render.py $b --calib photo --models "" \
   --refiner ours_r15j=$CK:anchor --refiner gagavatar_j=gagavatar --gain ours_r15j=$G --gain gagavatar_j=$G > $b/render_r15j.out 2>&1 || say "RENDER FAIL $b"; done
for b in /home/pasindu/hdtf_cross/*/; do nice -n 10 $SF -I $M/render.py $b --calib photo --models "" \
   --refiner ours_r15j=$CK:anchor --gain ours_r15j=$G > $b/render_r15j.out 2>&1 || say "RENDER FAIL $b"; done   # no fairness arm on cross (saves ~0.8 GB)
say rendered
nice -n 10 $SF -I $RV/motion_amp.py $T1 $FAIR > $RV/test1_motion_r15j.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $ARMS --json $RV/fvd_test1_r15j.json > $RV/test1_fvd_r15j.txt 2>&1 || say "FAIL fvd test1"
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $FAIR --base gagavatar_j --json $RV/fair_test1_fvd_jaw.json > $RV/fair_test1_fvd_jaw.txt 2>&1 || say "FAIL fair fvd test1"
nice -n 10 $SF -I $M/video_check.py $T1 $T1/clip.mp4 --skip 1 --step 1 > $RV/test1_videocheck_r15j.txt 2>&1 || say "FAIL vc test1"
nice -n 10 $SF -I $H/std_score.py $T1 --arms $ARMS --frames 100000 --json $RV/std_test1_r15j.json > $RV/test1_std_r15j.txt 2>&1 || say "FAIL std test1"
V2=/home/pasindu/realvid_bench/my_video2; VP=$RV/val_phone   # phone VAL: information only
nice -n 10 $SF -I $RV/motion_amp.py $V2 $FAIR > $VP/motion_r15j.txt 2>&1
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $ARMS --json $VP/fvd_r15j.json > $VP/fvd_r15j.txt 2>&1 || say "FAIL fvd val_phone"
nice -n 10 $SF -I $H/std_score.py $V2 --arms $ARMS --frames 100000 --json $VP/std_r15j.json > $VP/std_r15j.txt 2>&1 || say "FAIL std val_phone"
say "test1 + phone VAL done"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $ARMS --json $H/fvd_hdtf_test_r15j.json > $H/hdtf_fvd_r15j.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $FAIR --base gagavatar_j --json $H/fair_hdtf_fvd_jaw.json > $H/fair_hdtf_fvd_jaw.txt 2>&1 || say "FAIL fair fvd hdtf"
nice -n 10 $SF -I $H/hdtf_score.py $B/* --arms $ARMS --json $H/scores_hdtf_test_r15j.json > $H/hdtf_test_r15j_report.txt 2>&1 || say "FAIL face hdtf"
nice -n 10 $SF -I $H/std_score.py $B/* --arms $ARMS --json $H/std_hdtf_test_r15j.json > $H/std_hdtf_test_r15j.txt 2>&1 || say "FAIL std hdtf"
nice -n 10 $SF -I $H/cross_score.py /home/pasindu/hdtf_cross/* --arms gagavatar,semface,ours_r15,ours_r15j --json $H/cross_hdtf_test_r15j.json > $H/cross_hdtf_test_r15j.txt 2>&1 || say "FAIL cross"
say ALLDONE
