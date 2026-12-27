#!/bin/bash
# 26 Dec: cross-reenactment on HDTF for r13 (and r13s), same benches and scorer as r10 (r10_chain_b.sh).
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; X=/home/pasindu/hdtf_cross; CK=/home/pasindu/lite_runs/realft/r13/final.pt; H=files/hdtf-bench
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1} OMP_NUM_THREADS=8
L=$H/cross_r13.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
say START
for b in $X/*/; do nice -n 10 $SF -I files/multiview-bench/render.py $b --calib photo --models "" --refiner ours_r13=$CK:anchor > $b/render_r13.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
nice -n 10 $SF -I $H/cross_score.py $X/* --arms gagavatar,semface,ours_r10,ours_r13 --json $H/cross_hdtf_test_r13.json > $H/cross_hdtf_test_r13.txt 2>&1 || say "CROSS FAIL"
say ALLDONE
