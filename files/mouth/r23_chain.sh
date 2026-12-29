#!/bin/bash
# Addendum (z6): r23a (r22a with --w-eye 0.5) and r23b (r22a with --w-gan-eye 0.2); VAL with the sender lip and eye fix.
# Waits for free GPU memory (other users' jobs), never touches them.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; M=files/multiview-bench; H=files/hdtf-bench; O=files/mouth
R=/home/pasindu/lite_runs/realft; V2=/home/pasindu/realvid_bench/my_video2; BV=/home/pasindu/hdtf_bench_val
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/r23_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ "$(sha1sum $R/r20a/final.pt | cut -c1-12)" = 178408d155c7 ] || { say "FAIL r20a sha"; exit 1; }
free_gpu(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v n=$1 '$2>=n{print $1; exit}'; }
wait_gpu(){ local t=0 g; while :; do g=$(free_gpu $1); [ -n "$g" ] && { echo $g; return 0; }; sleep 120; t=$((t+120)); [ $t -ge 43200 ] && return 1; done; }
train(){   # name extra-args
  local N=$1; shift; local RD=$R/$N G
  for try in 1 2 3; do
    [ -e $RD/step02000.pt ] && break
    G=$(wait_gpu 11000) || { say "$N no GPU memory for 12 h"; break; }
    rm -f $RD/log.jsonl $RD/step*.pt $RD/best.pt; mkdir -p $RD; say "$N train try $try on GPU $G"
    CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I tools/train_realft.py --data /home/pasindu/ava256/realft --data /home/pasindu/hdtf_realft \
      --init $R/r20a/final.pt --full-splat --run-dir $RD --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 \
      --steps 2000 --batch 4 --lr 5e-5 --w-l1 1.0 --w-teacher 0.5 --teacher-res 512 --antialias --w-hf 2.0 --match-colour \
      --w-glow 2.0 --w-tint 1.0 --keep-all --val-every 500 --val-n 400 --seed 0 --real-frac 0.5 \
      --track-cache /home/pasindu/hdtf_realft/.track_all.pt --w-full 1.0 --full-min-iou 0.9 --full-outside 6 --accum 2 \
      --avatars-on-cpu "$@" > $RD.log 2>&1 && break
    say "$N TRAIN FAIL try $try: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RD.log)"; cp $RD.log $RD.try$try.log
    sleep 300
  done
  [ -e $RD/step02000.pt ] || { say "$N TRAIN GAVE UP"; return 1; }
  cp $RD/step02000.pt $RD/final.pt; chmod a-w $RD/final.pt; say "$N TRAINED $(sha1sum $RD/final.pt | cut -c1-12)"
}
say START
F="--w-mouth 1.0 --mouth-extra 2 --w-gan-mouth 0.1 --eye-extra 2"
train r23a $F --w-eye 0.5 --w-gan-eye 0.1 &
sleep 420      # let r23a take its memory before r23b looks for a card
train r23b $F --w-eye 1.0 --w-gan-eye 0.2 &
wait
[ -e $R/r23a/final.pt ] && [ -e $R/r23b/final.pt ] || { say "FAIL training"; exit 1; }
for b in $V2 $BV/*; do
  G=$(wait_gpu 6000) || { say "no GPU memory for render"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I $M/render.py $b --calib photo --models "" \
    --refiner ours_r23ale=$R/r23a/final.pt:anchor --refiner ours_r23ble=$R/r23b/final.pt:anchor \
    --lipfix ours_r23ale --lipfix ours_r23ble --eyefix ours_r23ale --eyefix ours_r23ble > $b/render_r23.out 2>&1 || say "RENDER FAIL $b"
done
say rendered
export CUDA_VISIBLE_DEVICES=$(wait_gpu 4000)
A=gagavatar,ours_r20alf,ours_r20ale,ours_r22ale,ours_r23ale,ours_r23ble
nice -n 10 $SF -I tools/lip_probe.py $V2 $BV/* --arms $A --json $O/val_probe_r23.json > $O/val_probe_r23.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I $H/hdtf_score.py $BV/* --arms $A --json $O/val_face_r23.json > $O/val_face_r23.txt 2>&1 || say "FAIL face"
say "face scored"
nice -n 10 $SF -I tools/mouth_score.py $BV/AdamSchiff $BV/ChrisVanHollen $BV/Radio38 $BV/Radio50 $V2 --arms $A \
  --json $O/val_mouth_r23.json > $O/val_mouth_r23.txt 2>&1 || say "FAIL mouth"
nice -n 10 $SF -I tools/fvd_score.py $BV/* --arms $A --json $O/val_fvd_r23.json > $O/val_fvd_r23.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $A --json $O/phone_fvd_r23.json > $O/phone_fvd_r23.txt 2>&1 || say "FAIL fvd phone"
nice -n 10 $SF -I $H/std_score.py $V2 --arms $A --frames 100000 --json $O/phone_std_r23.json > $O/phone_std_r23.txt 2>&1 || say "FAIL std phone"
say VALDONE
