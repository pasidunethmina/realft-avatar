#!/bin/bash
cd "/home/pasindu/Lightweight model/files/multiview-bench"; A=/home/pasindu/ava256; PY=/home/pasindu/lite-venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1
run(){ nice -n 10 $PY -I score_nogrid.py $1/*/ --align geo --size 512 --arms $2 --json scores_nogrid_$3.json > nogrid_$3.log 2>&1 || echo "FAIL $3"; }
run $A/bench_calib/p0 ours_realft3,ours_r3h,ours_r4h tune & run $A/bench_tiltfinal/3 ours_realft3 final3 & run $A/bench_tiltfinal/6 gagavatar final6 & wait; echo DONE
