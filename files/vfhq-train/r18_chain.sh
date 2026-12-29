#!/usr/bin/env bash
# VFHQ training subset -> r18 (FINAL_PROTOCOL addendum (x)): identity guard, prep (4 lanes), whole-frame targets,
# tracking-cache merge, train r18 = r15's recipe + a third --data folder, then VAL scoring against r15.
# Runs in rounds while the fetch is still going, so prep starts on the clips already downloaded.
set -u
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
H=files/hdtf-bench; M=files/multiview-bench; RV=files/realvid; VT=files/vfhq-train; R=/home/pasindu/lite_runs/realft
CL=/mnt/pasindu_drive/vfhq_train/clips; FL=/mnt/pasindu_drive/vfhq_train/fetch.log; OUT=/home/pasindu/vfhq_realft
BV=/home/pasindu/hdtf_bench_val; V2=/home/pasindu/realvid_bench/my_video2; VP=$RV/val_phone
GPU=${GPU:-0}; NL=${LANES:-4}
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
L=$VT/r18_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
say "START pid $$"
mkdir -p $VT/guard_rounds
round=0
while true; do
  done_fetch=0; grep -q "FETCH DONE" $FL 2>/dev/null && done_fetch=1
  round=$((round + 1))
  # 1. identity guard on clips not yet checked
  python3 -c "
import json, glob, os
seen = set()
for f in glob.glob('$VT/guard_rounds/*.json'): seen |= set(json.load(open(f)))
new = [c for c in sorted(glob.glob('$CL/*.mp4')) if c not in seen]
open('$VT/guard_rounds/todo.txt', 'w').write('\n'.join(new))
print(len(new))" > $VT/guard_rounds/n.txt
  n=$(cat $VT/guard_rounds/n.txt)
  if [ "$n" -gt 0 ]; then
    STAMP=$(date +%s); say "round $round: guard on $n new clips (fetch done: $done_fetch)"
    CUDA_VISIBLE_DEVICES=$GPU nice -n 10 $SF -I tools/identity_guard.py check $VT/guard.npz $(cat $VT/guard_rounds/todo.txt) \
      --json $VT/guard_rounds/g$STAMP.json > $VT/guard_rounds/g$STAMP.log 2>&1 || { say "GUARD FAIL round $round"; exit 1; }
    # 2. clips JSON of every kept clip so far
    python3 -c "
import json, glob, os
res = {}
for f in glob.glob('$VT/guard_rounds/g*.json'): res.update(json.load(open(f)))
keep = {os.path.basename(c)[:-4].replace('+', '_'): c for c, v in res.items() if v['keep']}
drop = {c: v for c, v in res.items() if not v['keep']}
json.dump(keep, open('$VT/kept_clips.json', 'w'), indent=1)
print(f'kept {len(keep)}, dropped {len(drop)}:', ', '.join(f\"{os.path.basename(c)} ({v['nearest']} {v['max_cos']})\" for c, v in drop.items()))" | while read -r line; do say "guard: $line"; done
  fi
  miss=$(python3 -c "
import json, os
k = json.load(open('$VT/kept_clips.json')) if os.path.exists('$VT/kept_clips.json') else {}
print(sum(not os.path.exists(f'$OUT/{n}/samples.json') for n in k))")
  passes=1; [ $done_fetch = 1 ] && passes=2           # last round: a second pass retries anything that failed
  for pass in $(seq 1 $passes); do
    [ "$miss" -gt 0 ] || break
    say "round $round pass $pass: prep $miss clips in $NL lanes"
    # 3. prep, NL lanes on one GPU (each lane skips folders already done)
    for k in $(seq 0 $((NL - 1))); do
      CUDA_VISIBLE_DEVICES=$GPU nice -n 10 $SF -I tools/prep_hdtf.py $OUT --clips $VT/kept_clips.json --ref-frac 0.33 --frames 30 \
        --lane $k/$NL > $VT/prep_r${round}p${pass}_$k.log 2>&1 &
    done
    wait
    say "round $round pass $pass prep: $(cat $VT/prep_r${round}p${pass}_*.log | grep -c 'real targets') built, $(cat $VT/prep_r${round}p${pass}_*.log | grep -c FAILED) failed"
    nice -n 10 $SF -I tools/prep_hdtf_full.py $OUT > $VT/full_r$round.log 2>&1 || say "FULL FAIL round $round"
    say "round $round full: $(grep 'FULL DONE' $VT/full_r$round.log)"
    grep -h FAILED $VT/prep_r${round}p${pass}_*.log | sed -E 's/^[^:]+: FAILED //' | cut -c1-160 | sort | uniq -c | sort -rn | head -3 | while read -r line; do say "  failures: $line"; done
    miss=$(python3 -c "
import json, os
k = json.load(open('$VT/kept_clips.json'))
print(sum(not os.path.exists(f'$OUT/{n}/samples.json') for n in k))")
  done
  [ $done_fetch = 1 ] && break
  sleep 300
done
say "PREPDONE: $(ls $OUT/*/samples.json | wc -l) people in $OUT, $(du -sh $OUT | cut -f1)"
# 4. one tracking cache holding studio + HDTF + VFHQ (r15's own cache file is left untouched)
$SF -I -c "
import torch, glob
m = torch.load('/home/pasindu/hdtf_realft/.track_all.pt', map_location='cpu', weights_only=False); n0 = len(m)
for p in sorted(glob.glob('$OUT/.track_[0-9]*.pt')): m.update(torch.load(p, map_location='cpu', weights_only=False))
torch.save(m, '$OUT/.track_all18.pt'); print('tracking cache entries', n0, '->', len(m))" >> $L 2>&1 || { say "CACHE MERGE FAIL"; exit 1; }
# 5. train r18
INIT=$R/r13_wide5_init.pt; RD=$R/r18; mkdir -p $RD
[ "$(sha1sum $INIT | cut -c1-40)" = d6bbea1089a04a27b26e4f98f40b0e9460ebeba8 ] || { say "init sha mismatch"; exit 1; }
( until [ -s $RD/log.jsonl ] && [ $(wc -l < $RD/log.jsonl) -ge 5 ]; do sleep 60; pgrep -f "train_realft.py.*$RD " > /dev/null || break; done
  [ -s $RD/log.jsonl ] && [ $(wc -l < $RD/log.jsonl) -ge 5 ] || exit 0
  v=$(python3 -c "import json; L=[json.loads(l) for l in open('$RD/log.jsonl')]; print(L[4]['val']['0-96']['dists_vs_gaga_pct'])")
  say "r18 step 2000 val 0-96 DISTS $v% (guard: stop if above -9.0)"
  if python3 -c "import sys; sys.exit(0 if $v > -9.0 else 1)"; then touch $RD/EARLY_STOP; pkill -f "train_realft.py.*$RD "; say "r18 EARLY STOP"; fi ) &
wait_gpu(){ while true; do f=$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$2" ] && return; sleep 120; done; }
for try in 1 2; do
  [ -e $RD/EARLY_STOP ] && { say "STOPPED at the step-2000 guard"; exit 0; }
  [ -e $RD/step06000.pt ] && break
  rm -f $RD/log.jsonl $RD/step*.pt $RD/best.pt; wait_gpu $GPU 14000; say "r18 train try $try on GPU $GPU"
  CUDA_VISIBLE_DEVICES=$GPU nice -n 10 $SF -I tools/train_realft.py --data /home/pasindu/ava256/realft --data /home/pasindu/hdtf_realft \
    --data $OUT --init $INIT --full-splat \
    --run-dir $RD --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 --steps 6000 --batch 4 --lr 1e-4 --w-l1 1.0 \
    --w-teacher 0.5 --teacher-res 512 --antialias --w-hf 2.0 --match-colour --w-glow 2.0 --w-tint 1.0 --keep-all --val-every 500 \
    --val-n 400 --seed 0 --real-frac 0.5 --track-cache $OUT/.track_all18.pt --w-full 1.0 --full-min-iou 0.9 --full-outside 6 \
    --accum 2 --avatars-on-cpu > $RD.log 2>&1 && break
  say "r18 TRAIN FAIL try $try: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RD.log)"; cp $RD.log $RD.try$try.log; sleep 300
done
[ -e $RD/step06000.pt ] || { say "r18 TRAIN GAVE UP"; exit 1; }
cp $RD/step06000.pt $RD/final.pt; chmod a-w $RD/final.pt; CK=$RD/final.pt
say "r18 TRAINED = step 6000, sha1 $(sha1sum $CK | cut -c1-12)"
# 6. VAL only (rule (x)): my_video2 + the 4 HDTF VAL speakers, against r15's existing VAL renders
for b in $V2/ $BV/*/; do CUDA_VISIBLE_DEVICES=$GPU nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r18=$CK:anchor > $b/render_r18.out 2>&1 || say "RENDER FAIL $b"; done
say "rendered on VAL"
export CUDA_VISIBLE_DEVICES=$GPU
ARMS=gagavatar,ours_r15,ours_r18; PARMS=gagavatar,semface,ours_r15,ours_r18
nice -n 10 $SF -I $RV/motion_amp.py $V2 $PARMS > $VP/motion_r18.txt 2>&1
nice -n 10 $SF -I $H/std_score.py $V2 --arms $PARMS --frames 100000 --json $VP/std_r18.json > $VP/std_r18.txt 2>&1 || say "FAIL std phone"
nice -n 10 $SF -I tools/fvd_score.py $V2 --arms $PARMS --json $VP/fvd_r18.json > $VP/fvd_r18.txt 2>&1 || say "FAIL fvd phone"
nice -n 10 $SF -I $H/hdtf_score.py $BV/* --arms $ARMS --json $H/r18_val_face.json > $H/r18_val_face.txt 2>&1 || say "FAIL face"
nice -n 10 $SF -I tools/fvd_score.py $BV/* --arms $ARMS --json $H/r18_val_fvd.json > $H/r18_val_fvd.txt 2>&1 || say "FAIL fvd"
say ALLDONE
