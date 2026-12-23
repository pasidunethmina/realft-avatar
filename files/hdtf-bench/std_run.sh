#!/bin/bash
cd "/home/pasindu/Lightweight model"; H=files/hdtf-bench
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
nice -n 10 /mnt/pasindu_drive/semface/.venv-train/bin/python -I $H/std_score.py /home/pasindu/hdtf_bench/* --arms gagavatar,semface,ours_realft3,ours_r6a,ours_r7f --json $H/std_hdtf_test.json > $H/std_hdtf_test.log 2>&1
echo "$(date '+%F %T') EXIT $?" >> $H/std_hdtf_test.log
