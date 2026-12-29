#!/bin/bash
# Labelled VFHQ-Test SECOND LOOK for the final system r20a + lip fix (VFHQ-Test already used 25 Dec; never used to choose).
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; O=files/mouth; V=files/vfhq-bench
CK=/home/pasindu/lite_runs/realft/r20a/final.pt
VB=/mnt/pasindu_drive/vfhq_bench; VX=/mnt/pasindu_drive/vfhq_cross
VA=gagavatar,ours_r15lf,ours_r20alf
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/r20a_vfhq_2nd.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ "$(sha1sum < $CK | cut -c1-12)" = 178408d155c7 ] || { say "FAIL r20a checksum"; exit 1; }
say "START: VFHQ second look, r20a + lip fix (labelled)"
OK=$(sed "s|^|$VB/|" $V/vfhq_clips_scored.txt)
rend(){ CUDA_VISIBLE_DEVICES=$1 nice -n 10 $SF -I $M/render.py $2 --calib photo --models "" \
          --refiner ours_r20alf=$CK:anchor --lipfix ours_r20alf > $2/render_r20a.out 2>&1 || say "RENDER FAIL $2"; }
( for b in $OK; do rend 0 $b; done ) &
( for b in $(ls -d $VX/*); do rend 1 $b; done ) &
wait
say "rendered: $(ls $VB/*/renders/v/ours_r20alf.avi | wc -l) clips, $(ls $VX/*/renders/v/ours_r20alf.avi | wc -l) cross"
( export CUDA_VISIBLE_DEVICES=0
  nice -n 10 $SF -I tools/fvd_score.py $OK --arms $VA --json $V/fvdfid_vfhq_2nd_r20a.json > $V/vfhq_2nd_fvdfid_r20a.txt 2>&1 || say "FAIL vfhq fvd"
  nice -n 10 $SF -I tools/lip_probe.py $OK --arms $VA --json $O/vfhq_probe_r20a.json > $O/vfhq_probe_r20a.txt 2>&1 || say "FAIL vfhq probe"
  nice -n 10 $SF -I tools/mouth_score.py $OK --arms $VA --json $O/vfhq_mouth_r20a.json > $O/vfhq_mouth_r20a.txt 2>&1 || say "FAIL vfhq mouth" ) &
( export CUDA_VISIBLE_DEVICES=1
  nice -n 10 $SF -I $H/hdtf_score.py $OK --arms $VA --json $V/scores_vfhq_2nd_r20a.json > $V/vfhq_2nd_face_r20a.txt 2>&1 || say "FAIL vfhq face"
  nice -n 10 $SF -I $H/std_score.py $OK --arms $VA --json $V/std_vfhq_2nd_r20a.json > $V/vfhq_2nd_std_r20a.txt 2>&1 || say "FAIL vfhq std"
  nice -n 10 $SF -I $H/cross_score.py $VX/* --hdtf $VB --arms $VA --json $V/cross_vfhq_2nd_r20a.json > $V/vfhq_2nd_cross_r20a.txt 2>&1 || say "FAIL vfhq cross" ) &
wait
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r15lf,ours_r20alf > $O/r20a_final_scoreboard.txt 2>&1
say ALLDONE
