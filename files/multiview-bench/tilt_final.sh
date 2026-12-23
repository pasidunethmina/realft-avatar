#!/bin/bash
cd "/home/pasindu/Lightweight model/files/multiview-bench"; S=$(ls /home/pasindu/ava256/bench_final)
for o in 3 6 9; do bash tilt_test.sh $o bench_final bench_tiltfinal $S > tiltfinal_$o.log 2>&1 & done; wait
grep -H "FAIL" tiltfinal_*.log; [ "$(cat tiltfinal_*.log | grep -c 'scale spread')" = 36 ] || { echo INCOMPLETE; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl
for o in 3 6 9; do /home/pasindu/lite-venv/bin/python -I score.py /home/pasindu/ava256/bench_tiltfinal/$o/*/ --align geo --size 512 --arms semface,ours_realft3 --json scores_tiltfinal_$o.json > tiltfinal_score_$o.log 2>&1 &
/mnt/pasindu_drive/semface/.venv-train/bin/python -I pose_check.py gagavatar,ours_realft3 /home/pasindu/ava256/bench_tiltfinal/$o/*/ > tiltfinal_pose_$o.log 2>&1 & done; wait
grep -H signed tiltfinal_pose_*.log; /home/pasindu/lite-venv/bin/python tilt_final.py
