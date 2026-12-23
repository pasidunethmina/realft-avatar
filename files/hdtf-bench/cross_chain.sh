#!/bin/bash
# Cross-reenactment on the 20 HDTF test speakers (make_cross.py pairs): render 4 frozen arms, score CSIM/AED/APD once.
cd "/home/pasindu/Lightweight model"; H="/home/pasindu/Lightweight model/files/hdtf-bench"; M=files/multiview-bench; L="$H/cross_chain.log"
R=/home/pasindu/lite_runs/realft; X=/home/pasindu/hdtf_cross
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
say "START pid $$"
for b in $X/*/; do
  [ -e $b/renders/v/ours_r7f.avi ] && continue
  nice -n 10 $SF -I $M/render.py $b --calib photo --models gagavatar,semface --refiner ours_r6a=$R/r6/best.pt:sparse:anchor \
     --refiner ours_r7f=$R/r7/final.pt:sparse:anchor > $b/render.out 2>&1 || say "RENDER FAIL $b"
done
say "rendered $(ls $X/*/renders/v/ours_r7f.avi | wc -l)"
nice -n 10 $SF -I "$H/cross_score.py" $X/* --arms gagavatar,semface,ours_r6a,ours_r7f --json "$H/cross_hdtf_test.json" > "$H/cross_hdtf_test.txt" 2>&1 || say "SCORE FAIL"
say ALLDONE
