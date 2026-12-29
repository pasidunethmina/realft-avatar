#!/bin/bash
# Addendum (z3): r20a (lip critic 0.1) and r20b (lip critic 0.3), both --w-mouth 1.0 --mouth-extra 2, r15 codes; VAL with the sender lip fix.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; M=files/multiview-bench; H=files/hdtf-bench; O=files/mouth
R=/home/pasindu/lite_runs/realft; V2=/home/pasindu/realvid_bench/my_video2; BV=/home/pasindu/hdtf_bench_val
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$O/r20_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
[ "$(sha1sum $R/r15/final.pt | cut -c1-12)" = 22c8b7512d3b ] || { say "FAIL r15 sha"; exit 1; }
train(){   # name gpu extra-args
  local N=$1 G=$2; shift 2; local RD=$R/$N
  for try in 1 2; do
    [ -e $RD/step03000.pt ] && break
    rm -f $RD/log.jsonl $RD/step*.pt $RD/best.pt; mkdir -p $RD; say "$N train try $try on GPU $G"
    CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I tools/train_realft.py --data /home/pasindu/ava256/realft --data /home/pasindu/hdtf_realft \
      --init $R/r15/final.pt --full-splat --run-dir $RD --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 \
      --steps 3000 --batch 4 --lr 5e-5 --w-l1 1.0 --w-teacher 0.5 --teacher-res 512 --antialias --w-hf 2.0 --match-colour \
      --w-glow 2.0 --w-tint 1.0 --keep-all --val-every 500 --val-n 400 --seed 0 --real-frac 0.5 \
      --track-cache /home/pasindu/hdtf_realft/.track_all.pt --w-full 1.0 --full-min-iou 0.9 --full-outside 6 --accum 2 \
      --avatars-on-cpu "$@" > $RD.log 2>&1 && break
    say "$N TRAIN FAIL try $try: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RD.log)"; cp $RD.log $RD.try$try.log
    G=0; sleep 120        # second try on the 24 GB card
  done
  [ -e $RD/step03000.pt ] || { say "$N TRAIN GAVE UP"; return 1; }
  cp $RD/step03000.pt $RD/final.pt; chmod a-w $RD/final.pt; say "$N TRAINED $(sha1sum $RD/final.pt | cut -c1-12)"
}
say START
train r20b 0 --w-mouth 1.0 --mouth-extra 2 --w-gan-mouth 0.3 &
sleep 240
train r20a 1 --w-mouth 1.0 --mouth-extra 2 --w-gan-mouth 0.1 &
wait
[ -e $R/r20a/final.pt ] && [ -e $R/r20b/final.pt ] || { say "FAIL training"; exit 1; }
i=0
for b in $V2 $BV/*; do
  CUDA_VISIBLE_DEVICES=$((i % 2)) nice -n 10 $SF -I $M/render.py $b --calib photo --models "" \
    --refiner ours_r20alf=$R/r20a/final.pt:anchor --refiner ours_r20blf=$R/r20b/final.pt:anchor \
    --lipfix ours_r20alf --lipfix ours_r20blf > $b/render_r20.out 2>&1 || say "RENDER FAIL $b" &
  i=$((i + 1)); [ $((i % 2)) -eq 0 ] && wait
done
wait
say rendered
export CUDA_VISIBLE_DEVICES=0
A=gagavatar,ours_r15lf,ours_r20alf,ours_r20blf
nice -n 10 $SF -I tools/mouth_score.py $BV/AdamSchiff $BV/ChrisVanHollen $BV/Radio38 $BV/Radio50 $V2 --arms $A,liveportrait \
  --json $O/val_mouth_r20.json --grid $O/val_mouth_r20_grid.jpg > $O/val_mouth_r20.txt 2>&1 || say "FAIL mouth"
nice -n 10 $SF -I tools/lip_probe.py $V2 $BV/* --arms $A --json $O/val_probe_r20.json > $O/val_probe_r20.txt 2>&1 || say "FAIL probe"
nice -n 10 $SF -I $H/hdtf_score.py $BV/* --arms $A --json $O/val_face_r20.json > $O/val_face_r20.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I tools/fvd_score.py $BV/* --arms $A --json $O/val_fvd_r20.json > $O/val_fvd_r20.txt 2>&1 || say "FAIL fvd hdtf"
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $A --json $O/phone_fvd_r20.json > $O/phone_fvd_r20.txt 2>&1 || say "FAIL fvd phone"
nice -n 10 $SF -I $H/std_score.py $V2 --arms $A --frames 100000 --json $O/phone_std_r20.json > $O/phone_std_r20.txt 2>&1 || say "FAIL std phone"
say VALDONE
