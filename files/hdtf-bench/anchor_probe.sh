#!/bin/bash
# 26 Dec: does the hard cut-out (":anchor") cause our extra FVD gap? r10 rendered with a soft cut-out and with none.
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; B=/home/pasindu/hdtf_bench; T1=/home/pasindu/realvid_bench/test1; CK=/home/pasindu/lite_runs/realft/r10/chosen.pt
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=8
L=files/hdtf-bench/anchor_probe.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
say START
for b in $B/*/ $T1/; do nice -n 10 $SF -I files/multiview-bench/render.py $b --calib photo --models "" --refiner ours_r10s=$CK:sparse:anchorsoft --refiner ours_r10g=$CK:sparse:gain > $b/render_anchorprobe.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
A=gagavatar,semface,ours_r10,ours_r10s,ours_r10g
nice -n 10 $SF -I tools/fvd_score.py $T1 --arms $A --json files/realvid/fvd_test1_anchorprobe.json > files/realvid/test1_fvd_anchorprobe.txt 2>&1 || say "FAIL fvd test1"
nice -n 10 $SF -I files/realvid/motion_amp.py $T1 $A > files/realvid/test1_motion_anchorprobe.txt 2>&1
say "test1 done"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --json files/hdtf-bench/fvd_hdtf_test_anchorprobe.json > files/hdtf-bench/hdtf_fvd_anchorprobe.txt 2>&1 || say "FAIL fvd hdtf"
say ALLDONE
