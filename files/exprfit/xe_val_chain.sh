#!/bin/bash
# Addendum (z9): eyes held firmer (--w-eyes 10), VALIDATION only (4 HDTF VAL speakers + my_video2). Written before any result.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; M=files/multiview-bench; H=files/hdtf-bench; O=files/exprfit
CK=/home/pasindu/lite_runs/realft/r23a/final.pt; V2=/home/pasindu/realvid_bench/my_video2; BV=/home/pasindu/hdtf_bench_val
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/xe_val_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
free_gpu(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v n=$1 '$2>=n{print $1; exit}'; }
wait_gpu(){ local t=0 g; while :; do g=$(free_gpu $1); [ -n "$g" ] && { echo $g; return 0; }; sleep 60; t=$((t+60)); [ $t -ge 43200 ] && return 1; done; }
[ "$(sha1sum < $CK | cut -c1-12)" = 1f6a593270b5 ] || { say "FAIL r23a checksum"; exit 1; }
say START
G=$(wait_gpu 5000) || { say "no GPU"; exit 1; }
CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I tools/expr_fit.py $BV/* $V2 --eyefix --w-eyes 10 --out exprfit_e10.npz > $O/fit_val_e10.txt 2>&1 || { say "FAIL fit"; exit 1; }
say "fitted: $(grep -c 'frames fitted' $O/fit_val_e10.txt) benches"
for b in $BV/* $V2; do
  G=$(wait_gpu 5000) || { say "no GPU"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I $M/render.py $b --calib photo --models "" \
    --refiner ours_r23axe=$CK:anchor --exprfit ours_r23axe=exprfit_e10.npz \
    > $b/render_xe.out 2>&1 || say "RENDER FAIL $b"
done
G=$(wait_gpu 8000) || { say "no GPU"; exit 1; }
say "rendered"
export CUDA_VISIBLE_DEVICES=$(wait_gpu 4000)
A=gagavatar,ours_r23ale,ours_r23axf,ours_r23axe,liveportrait
nice -n 10 $SF -I tools/lip_probe.py $V2 $BV/* --arms $A --json $O/xe_val_probe.json > $O/xe_val_probe.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I tools/mouth_score.py $BV/AdamSchiff $BV/ChrisVanHollen $BV/Radio38 $BV/Radio50 $V2 --arms $A \
  --json $O/xe_val_mouth.json --grid $O/xe_val_mouth_grid.jpg > $O/xe_val_mouth.txt 2>&1 || say "FAIL mouth"
nice -n 10 $SF -I $H/hdtf_score.py $BV/* --arms $A --json $O/xe_val_face.json > $O/xe_val_face.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I $H/std_score.py $BV/* --arms $A --json $O/xe_val_std.json > $O/xe_val_std.txt 2>&1 || say "FAIL std hdtf val"
nice -n 10 $SF -I $H/std_score.py $V2 --arms $A --frames 100000 --json $O/xe_phone_std.json > $O/xe_phone_std.txt 2>&1 || say "FAIL std phone"
nice -n 10 $SF -I tools/fvd_score.py $BV/* --arms $A --json $O/xe_val_fvd.json > $O/xe_val_fvd.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $A --json $O/xe_phone_fvd.json > $O/xe_phone_fvd.txt 2>&1 || say "FAIL fvd phone"
say VALDONE
