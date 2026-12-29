#!/bin/bash
# Quick check of the sender eye fix (tools/eye_retarget.py) on the VAL clips: r20a + lip fix with and without it.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; M=files/multiview-bench; O=files/mouth
CK=/home/pasindu/lite_runs/realft/r20a/final.pt
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
VAL="/home/pasindu/hdtf_bench_val/AdamSchiff /home/pasindu/hdtf_bench_val/ChrisVanHollen /home/pasindu/hdtf_bench_val/Radio38 /home/pasindu/hdtf_bench_val/Radio50 /home/pasindu/realvid_bench/my_video2"
L=$O/eye_probe_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
say START
nice -n 10 $SF -I tools/eye_retarget.py $VAL > $O/val_eyefix.txt 2>&1 || say "FAIL eyefix"
for b in $VAL; do
  nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r20ale=$CK:anchor --refiner gagavatar_le=gagavatar \
    --lipfix ours_r20ale --eyefix ours_r20ale --lipfix gagavatar_le --eyefix gagavatar_le > $b/render_eye.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
nice -n 10 $SF -I tools/lip_probe.py $VAL --arms gagavatar,gagavatar_le,ours_r15lf,ours_r20alf,ours_r20ale --json $O/val_probe_eye.json > $O/val_probe_eye.txt 2>&1 || say "FAIL probe"
say DONE
