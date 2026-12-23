#!/bin/bash
# calibrated training pairs -> r3h / r4h (6 tuning people held out) -> render+score on those 6 -> r4 on everybody. GPU 1 only.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; AVA=/home/pasindu/ava256; L=$M/r4_chain.log
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python; RUNS=/home/pasindu/lite_runs/realft
HOLD=BPM833,BUS250,CMZ386,CVR434,CYQ521,DAT749
say(){ echo "$(date '+%F %T') $*" >> $L; }
say "START pid $$"; rm -f $AVA/.refetch_done
ALL=$(grep -v '^#' $AVA/train_ids.txt | grep -v CPA784); A1=; A2=
for c in $ALL; do if ls $AVA/data/$c/decoder/image/*.zip > /dev/null 2>&1; then A1="$A1 $c"; else A2="$A2 $c"; fi; done; IDS="$A1 $A2"   # local people first
( for c in $IDS; do ls $AVA/data/$c/decoder/image/*.zip > /dev/null 2>&1 && { touch $AVA/data/$c/.ready; continue; }
    for t in 1 2 3; do $PY -I $AVA/slim_fetch.py $c --frames 60 --data $AVA/data >> $M/r4_fetch.log 2>&1 && { say "fetched $c"; touch $AVA/data/$c/.ready; break; }; sleep 30; done
  done; touch $AVA/.refetch_done ) &
prep(){ k=0; for c in $IDS; do sid=${c##*--}; k=$((k+1)); [ $((k%3)) = $1 ] || continue
    d=$AVA/data/$c; until [ -e $d/.ready ] || [ -e $AVA/.refetch_done ]; do sleep 20; done
    [ -e $d/.ready ] || { say "NO RAW DATA $sid"; continue; }
    for t in 1 2; do OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 nice -n 10 $SF -I tools/prep_realft.py $AVA/realft_calib --src $AVA/realft --calib photo --only $sid > $M/r4_prep_$sid.log 2>&1 && break; done
    [ -e $AVA/realft_calib/$sid/samples.json ] && say "prepped $sid" || say "PREP FAIL $sid"; done; }
prep 0 & prep 1 & prep 2 & wait
n=$(ls $AVA/realft_calib/*/samples.json | wc -l); say "prep done: $n people"; [ $n = 31 ] || { say "STOP: expected 31 people"; exit 1; }
train(){ name=$1; data=$2; excl=$3
  for t in 1 2 3; do rm -rf $RUNS/$name; mkdir -p $RUNS/$name
    nice -n 10 $SF -I tools/train_realft.py --data $data --init /home/pasindu/lite_runs/splat_refiner/sparse50k_b5/student.pt --run-dir $RUNS/$name \
      --steps 12000 --batch 4 --val-every 1000 --teacher-res 512 --exclude "$excl" > $RUNS/$name.log 2>&1 && { say "trained $name: $(tail -1 $RUNS/$name.log)"; return 0; }
    say "train $name attempt $t failed: $(grep -m1 -oE 'OutOfMemoryError|[A-Za-z]*Error.*' $RUNS/$name.log | cut -c1-150)"; sleep 120; done; say "STOP: $name did not train"; exit 1; }
train r3h $AVA/realft $HOLD; train r4h $AVA/realft_calib $HOLD
for s in ${HOLD//,/ }; do
  nice -n 10 $SF -I $M/render.py $AVA/bench_calib/p0/$s --calib photo --models "" --refiner ours_r3h=$RUNS/r3h/best.pt:sparse --refiner ours_r4h=$RUNS/r4h/best.pt:sparse > $M/r4_render.log 2>&1 || say "RENDER FAIL p0 $s"
  nice -n 10 $SF -I $M/render.py $AVA/bench_tilt/0/$s --models "" --refiner ours_r3h=$RUNS/r3h/best.pt:sparse > $M/r4_render.log 2>&1 || say "RENDER FAIL tilt0 $s"; done
$PY -I $M/score.py $AVA/bench_calib/p0/*/ --align geo --size 512 --arms semface,ours_r3h,ours_r4h --json $M/scores_r4h_photo.json > $M/r4_score_photo.log 2>&1 || say "SCORE FAIL photo"
$PY -I $M/score.py $AVA/bench_tilt/0/*/ --align geo --size 512 --arms ours_r3h --json $M/scores_r4h_tilt0.json > $M/r4_score_tilt0.log 2>&1 || say "SCORE FAIL tilt0"
$SF -I $M/pose_check.py gagavatar,ours_r3h,ours_r4h $AVA/bench_calib/p0/*/ > $M/r4_pose.log 2>&1 || say "POSE FAIL"
say "COMPARED (r3h vs r4h ready)"
train r4 $AVA/realft_calib ""
say ALLDONE
