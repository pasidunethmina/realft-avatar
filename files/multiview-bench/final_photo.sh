#!/bin/bash
# the final 12 with the enrolment-photo calibration: render (3 lanes), re-align, then score raw + filtered + pose together. GPU 1 only.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; A=/home/pasindu/ava256; D=$A/bench_finalphoto; R3=/home/pasindu/lite_runs/realft/r3/best.pt
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
one(){ s=$1; b=$D/$s; mkdir -p $b; for f in meta.json ref.png drive.npz targets; do ln -sfn $A/bench_final/$s/$f $b/$f; done
  nice -n 10 $SF -I $M/render.py $b --calib photo --models gagavatar,semface --refiner ours_realft3=$R3:sparse > $b/render.out 2>&1 || { echo "FAIL render $s"; tail -2 $b/render.out; return 1; }
  nice -n 10 $SF -I $M/realign.py $b > $b/realign.out 2>&1 || { echo "FAIL align $s"; return 1; }; echo "$s $(grep -h calibration $b/render.out) $(grep -h 'scale spread' $b/realign.out)"; }
export -f one; export M A D R3 SF PY
ls $A/bench_final | xargs -P 3 -I{} bash -c 'one {}'
[ $(ls $D/*/align.npz | wc -l) = 12 ] || { echo "INCOMPLETE"; exit 1; }
nice -n 10 $PY -I $M/score.py $D/*/ --align geo --size 512 --arms semface,ours_realft3 --json $M/scores_finalphoto.json > $M/finalphoto.log 2>&1 & a=$!
nice -n 10 $PY -I $M/score_nogrid.py $D/*/ --align geo --size 512 --arms semface,ours_realft3 --json $M/scores_finalphoto_nogrid.json > $M/finalphoto_nogrid.log 2>&1 & b=$!
nice -n 10 $SF -I $M/pose_check.py gagavatar,ours_realft3 $D/*/ > $M/finalphoto_pose.log 2>&1 & c=$!
wait $a || echo "FAIL score"; wait $b || echo "FAIL nogrid"; wait $c || echo "FAIL pose"; echo DONE
