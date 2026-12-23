#!/bin/bash
# Build HDTF TRAIN + VAL real-frame pairs (tools/prep_hdtf.py), 2 lanes on GPU 0.
cd "/home/pasindu/Lightweight model"; H="/home/pasindu/Lightweight model/files/hdtf-bench"
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3 OPENCV_FOR_THREADS_NUM=3
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
echo "$(date '+%F %T') START pid $$" >> "$H/prep_chain.log"
for k in 0 1; do nice -n 10 $SF tools/prep_hdtf.py /home/pasindu/hdtf_realft --lane $k/2 2>&1 | grep --line-buffered -E "^== |FAILED|PREP DONE|Error" > "$H/prep_lane$k.log" & done; wait
echo "$(date '+%F %T') PREPDONE $(ls /home/pasindu/hdtf_realft/*/samples.json | wc -l) speakers" >> "$H/prep_chain.log"
