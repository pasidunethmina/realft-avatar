#!/bin/bash
# LABELLED SECOND LOOK at VFHQ-Test for the one chosen final model (FINAL_PROTOCOL: VFHQ-Test was already used on
# 25 Dec, so this is not a clean test and is never used to choose between models). Same 49 clips and 49 cross pairs,
# same scorers; files end in _2nd so they sit beside the 25 Dec scores.
#   bash second_look.sh <arm name, e.g. ours_r15> <checkpoint>
set -u
cd "/home/pasindu/Lightweight model"
NAME=$1; CK=$2; V=files/vfhq-bench; M=files/multiview-bench; H=files/hdtf-bench
B=/mnt/pasindu_drive/vfhq_bench; X=/mnt/pasindu_drive/vfhq_cross; L=$V/second_look.log
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; ARMS=gagavatar,semface,ours_r10,$NAME
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4
say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ -e $V/scores_vfhq_2nd.json ] && { say "FAIL second look already scored"; exit 1; }
say "START second look: $NAME = $CK sha1 $(sha1sum < $CK | cut -c1-12)"
OK=($(sed "s|^|$B/|" $V/vfhq_clips_scored.txt))
for b in "${OK[@]}" $X/*; do [ -e $b/renders/v/$NAME.avi ] && continue
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner $NAME=$CK:anchor > $b/render_2nd.out 2>&1 || say "RENDER FAIL $b"; done
say "rendered: $(ls $B/*/renders/v/$NAME.avi | wc -l) clips, $(ls $X/*/renders/v/$NAME.avi | wc -l) cross pairs"
nice -n 10 $SF -I $H/hdtf_score.py "${OK[@]}" --arms $ARMS --json $V/scores_vfhq_2nd.json > $V/vfhq_2nd_face_report.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I tools/fvd_score.py "${OK[@]}" --arms $ARMS --json $V/fvdfid_vfhq_2nd.json > $V/vfhq_2nd_fvdfid.txt 2>&1 || say "FAIL fvd"
nice -n 10 $SF -I $H/std_score.py "${OK[@]}" --arms $ARMS --json $V/std_vfhq_2nd.json > $V/vfhq_2nd_std_report.txt 2>&1 || say "FAIL std"
nice -n 10 $SF -I $H/cross_score.py $X/* --hdtf $B --arms $ARMS --json $V/cross_vfhq_2nd.json > $V/vfhq_2nd_cross_report.txt 2>&1 || say "FAIL cross"
say ALLDONE
