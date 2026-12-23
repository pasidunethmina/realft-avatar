#!/bin/bash
# calib_test.sh: the 6 TUNING people with the per-person photo calibration, alone (p0) and with a constant left-over pitch (p2), then pose and scores.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python; R3=/home/pasindu/lite_runs/realft/r3/best.pt
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
one(){ o=$1; for A in /home/pasindu/ava256/bench_tune/*/; do s=$(basename $A); b=/home/pasindu/ava256/bench_calib/p$o/$s; mkdir -p $b
  for f in meta.json ref.png drive.npz targets; do ln -sfn $A$f $b/$f; done
  nice -n 10 $SF -I $M/render.py $b --calib photo --head-pitch=$o --models gagavatar,semface --refiner ours_realft3=$R3:sparse > $b/render.out 2>&1 || { echo "FAIL render p$o $s"; tail -3 $b/render.out; return 1; }
  grep calibration $b/render.out; nice -n 10 $SF -I $M/realign.py $b 2>&1 | grep "scale spread"; done
  $SF -I $M/pose_check.py gagavatar,semface,ours_realft3 /home/pasindu/ava256/bench_calib/p$o/*/ > $M/calib_pose_p$o.log 2>&1 || echo "FAIL pose p$o"
  $PY -I $M/score.py /home/pasindu/ava256/bench_calib/p$o/*/ --align geo --size 512 --arms semface,ours_realft3 --json $M/scores_calib_p$o.json > $M/calib_score_p$o.log 2>&1 || echo "FAIL score p$o"; }
one 0 & one 2 & wait; echo DONE; grep -H signed $M/calib_pose_p*.log
