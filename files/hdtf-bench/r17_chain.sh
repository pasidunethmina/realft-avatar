#!/usr/bin/env bash
# r17 (photo-aware refiner, --refcond 3) and its control r15c (same 3000 extra steps, no photo), both from r15
# (FINAL_PROTOCOL addendum (v)); trained side by side (r17 on GPU 0, r15c on GPU 1), rendered and scored on VAL only.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; R=/home/pasindu/lite_runs/realft
BV=/home/pasindu/hdtf_bench_val; V2=/home/pasindu/realvid_bench/my_video2; VP=$RV/val_phone
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$H/r17_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
INIT=$R/r15/final.pt
[ "$(sha1sum $INIT | cut -c1-12)" = 22c8b7512d3b ] || { say "r15 sha mismatch"; exit 1; }
wait_gpu(){ while true; do f=$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$2" ] && return; sleep 120; done; }
run(){ TAG=$1; GPU=$2; EXTRA=$3; RD=$R/$TAG; mkdir -p $RD
  ( until [ -s $RD/log.jsonl ] && [ $(wc -l < $RD/log.jsonl) -ge 5 ]; do sleep 60; pgrep -f "train_realft.py.*$RD " > /dev/null || break; done
    [ -s $RD/log.jsonl ] && [ $(wc -l < $RD/log.jsonl) -ge 5 ] || exit 0
    v=$(python3 -c "import json; L=[json.loads(l) for l in open('$RD/log.jsonl')]; print(L[4]['val']['0-96']['dists_vs_gaga_pct'])")
    say "$TAG step 2000 val 0-96 DISTS $v% (guard: stop if above -9.0)"
    if python3 -c "import sys; sys.exit(0 if $v > -9.0 else 1)"; then touch $RD/EARLY_STOP; pkill -f "train_realft.py.*$RD "; say "$TAG EARLY STOP"; fi ) &
  for try in 1 2; do
    [ -e $RD/EARLY_STOP ] && return 1
    [ -e $RD/step03000.pt ] && break
    rm -f $RD/log.jsonl $RD/step*.pt $RD/best.pt; wait_gpu $GPU 13000; say "$TAG train try $try on GPU $GPU"
    CUDA_VISIBLE_DEVICES=$GPU nice -n 10 $SF -I tools/train_realft.py --data /home/pasindu/ava256/realft --data /home/pasindu/hdtf_realft --init $INIT --full-splat \
      --run-dir $RD --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 --steps 3000 --batch 4 --lr 5e-5 --w-l1 1.0 \
      --w-teacher 0.5 --teacher-res 512 --antialias --w-hf 2.0 --match-colour --w-glow 2.0 --w-tint 1.0 --keep-all --val-every 500 \
      --val-n 400 --seed 0 --real-frac 0.5 --track-cache /home/pasindu/hdtf_realft/.track_all.pt --w-full 1.0 --full-min-iou 0.9 --full-outside 6 --accum 2 --avatars-on-cpu $EXTRA > $RD.log 2>&1 && break
    say "$TAG TRAIN FAIL try $try: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RD.log)"; cp $RD.log $RD.try$try.log; sleep 300
  done
  [ -e $RD/step03000.pt ] || { say "$TAG TRAIN GAVE UP"; return 1; }
  cp $RD/step03000.pt $RD/final.pt; chmod a-w $RD/final.pt
  say "$TAG TRAINED, sha1 $(sha1sum $RD/final.pt | cut -c1-12)"
  for b in $V2/ $BV/*/; do CUDA_VISIBLE_DEVICES=$GPU nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_$TAG=$RD/final.pt:anchor > $b/render_$TAG.out 2>&1 || say "$TAG RENDER FAIL $b"; done
  say "$TAG rendered on VAL"; }
say START
run r17 0 "--refcond 3" & P1=$!
run r15c 1 "" & P2=$!
wait $P1; wait $P2
ARMS=gagavatar,ours_r15; PARMS=gagavatar,semface,ours_r15
for t in r15c r17; do [ -e $R/$t/final.pt ] && { ARMS=$ARMS,ours_$t; PARMS=$PARMS,ours_$t; }; done
say "scoring VAL arms $ARMS"
export CUDA_VISIBLE_DEVICES=0
nice -n 10 $SF -I $RV/motion_amp.py $V2 $PARMS > $VP/motion_r17.txt 2>&1
nice -n 10 $SF -I $H/std_score.py $V2 --arms $PARMS --frames 100000 --json $VP/std_r17.json > $VP/std_r17.txt 2>&1 || say "FAIL std phone"
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $PARMS --json $VP/fvd_r17.json > $VP/fvd_r17.txt 2>&1 || say "FAIL fvd phone"
nice -n 10 $SF -I $H/hdtf_score.py $BV/* --arms $ARMS --json $H/r17_val_face.json > $H/r17_val_face.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I tools/fvd_score.py $BV/* --arms $ARMS --json $H/r17_val_fvd.json > $H/r17_val_fvd.txt 2>&1 || say "FAIL fvd"
say ALLDONE
