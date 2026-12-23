#!/bin/bash
cd "/home/pasindu/Lightweight model"; L="/home/pasindu/Lightweight model/files/hdtf-bench/full_prep.log"
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2
echo "$(date '+%F %T') START" >> "$L"
for k in 0 1 2; do nice -n 10 /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/prep_hdtf_full.py /home/pasindu/hdtf_realft --lane $k/3 2>&1 | grep --line-buffered -E "^== |DONE|Error|Traceback" > "${L%.log}_$k.log" & done; wait
echo "$(date '+%F %T') FULLDONE $(ls /home/pasindu/hdtf_realft/*/full.json | wc -l) speakers; $(cat ${L%.log}_*.log | grep 'FULL DONE')" >> "$L"
