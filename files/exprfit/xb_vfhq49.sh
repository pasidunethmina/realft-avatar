#!/bin/bash
# (29 Dec) One VFHQ clip (Clip_G0DGRma...) and its cross pair were skipped by the fit (MediaPipe VIDEO mode missed frame 0).
# Fixed with the IMAGE-mode ref.png fallback, fitted and rendered at 20:10. This re-runs the VFHQ scores that ran before
# the render existed (face, standard, cross, motion, mouth: cached per clip, so only the new clip is computed) and the
# scoreboard, after the z11 chain has finished. FVD/FID on VFHQ ran after the render, so it already has all 49.
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; O=files/exprfit; V=files/vfhq-bench
VB=/mnt/pasindu_drive/vfhq_bench; VX=/mnt/pasindu_drive/vfhq_cross
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=1
A=gagavatar,ours_r23ale,ours_r23axb
OK=$(sed "s#^#$VB/#" $V/vfhq_clips_scored.txt)
L=$O/xb_test_chain.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
until grep -qE "ALLDONE" $L; do sleep 60; done
say "VFHQ49 START: re-scoring VFHQ with the 49th clip"
nice -n 10 $SF -I $H/hdtf_score.py $OK --arms $A --json $V/scores_vfhq_2nd_xb.json > $V/vfhq_2nd_face_xb.txt 2>&1 || say "FAIL vfhq face"
nice -n 10 $SF -I $H/std_score.py $OK --arms $A --json $V/std_vfhq_2nd_xb.json > $V/vfhq_2nd_std_xb.txt 2>&1 || say "FAIL vfhq std"
nice -n 10 $SF -I $H/cross_score.py $VX/* --hdtf $VB --arms $A --json $V/cross_vfhq_2nd_xb.json > $V/vfhq_2nd_cross_xb.txt 2>&1 || say "FAIL vfhq cross"
nice -n 10 $SF -I tools/lip_probe.py $OK --arms $A --json $O/xb_vfhq_probe.json > $O/xb_vfhq_probe.txt 2>&1 || say "FAIL vfhq probe"
nice -n 10 $SF -I tools/mouth_score.py $OK --arms $A --json $O/xb_vfhq_mouth.json > $O/xb_vfhq_mouth.txt 2>&1 || say "FAIL vfhq mouth"
python3 tools/scoreboard.py --md files/SCOREBOARD.md --models ours_r23ale,ours_r23axb > $O/xb_test_scoreboard.txt 2>&1
say "VFHQ49 DONE"
