#!/bin/bash
# r7 (FINAL_PROTOCOL.md, 22 Dec addenda): wait for HDTF + studio data, train from r6 on both (1/2 each), freeze, render r7 + anchor on the HDTF test benches
# and the third studio set, then score both ONCE. Refuses to score a test whose score file exists. GPU: 1 if >= 9 GB free, else 0.
cd "/home/pasindu/Lightweight model"; H="/home/pasindu/Lightweight model/files/hdtf-bench"; M=files/multiview-bench; L="$H/r7_chain.log"
D=/home/pasindu/hdtf_realft; A=/home/pasindu/ava256; B=/home/pasindu/hdtf_bench; F3=$A/bench_final3; R=/home/pasindu/lite_runs/realft; RUN=$R/r7
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
gpu(){ while true; do for g in 1 0; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g); [ "$f" -ge 9000 ] && { echo $g; return; }; done; sleep 120; done; }
say "START v2 pid $$"
until grep -q PREPDONE "$H/prep_chain.log" 2>/dev/null && grep -q TRAINDATA2 $M/studio_chain.log 2>/dev/null; do sleep 120; done
say "data: $(tail -1 "$H/prep_chain.log") | $(grep TRAINDATA2 $M/studio_chain.log)"
$SF -I -c "
import torch, glob
m = {}
for p in sorted(glob.glob('$D/.track_[0-9]*.pt') + glob.glob('$A/realft/.track_[0-9]*.pt')): m.update(torch.load(p, map_location='cpu', weights_only=False))
torch.save(m, '$D/.track_all.pt'); print('tracking cache entries', len(m))" >> "$L" 2>&1 || { say "CACHE MERGE FAIL"; exit 1; }
if ! grep -q "TRAIN DONE" $RUN.log 2>/dev/null; then
  [ -e $RUN ] && { say "STOP: $RUN exists"; exit 1; }
  G=$(gpu); say "training on GPU $G"
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I tools/train_realft.py --data $A/realft --data $D --init $R/r6/best.pt --run-dir $RUN \
    --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 --steps 6000 --batch 4 --val-every 500 --teacher-res 512 --antialias --w-hf 2 \
    --match-colour --w-glow 2 --w-tint 1 --real-frac 0.5 --keep-all --track-cache $D/.track_all.pt > $RUN.log 2>&1 || { say "STOP: training failed: $(grep -E 'Error|error' $RUN.log | tail -1)"; exit 1; }
fi
say "TRAINED $(tail -1 $RUN.log)"; chmod a-w $RUN/best.pt; say "r7 frozen: $(sha1sum $RUN/best.pt | cut -c1-12)"
# ---- HDTF test
until grep -q BENCHDONE "$H/bench_chain.log" 2>/dev/null; do sleep 120; done
if [ -e "$H/scores_hdtf_test.json" ]; then say "HDTF test already scored: skipped"; else
  G=$(gpu); say "HDTF render + score on GPU $G"
  for b in $B/*/; do s=$(basename $b); [ -s $b/renders/v/ours_r6a.avi ] || { say "missing baseline renders $s, left out"; continue; }
    CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r7a=$RUN/best.pt:sparse:anchor > $b/render_r7.out 2>&1 || say "R7 RENDER FAIL $s"; done
  say "r7 rendered on HDTF: $(ls $B/*/renders/v/ours_r7a.avi | wc -l)"
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I "$H/hdtf_score.py" $B/* --arms gagavatar,semface,ours_realft3,ours_r6a,ours_r7a --json "$H/scores_hdtf_test.json" > "$H/hdtf_test_report.txt" 2>&1 || say "HDTF SCORE FAIL"
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I "$H/hdtf_score.py" $B/* --arms ours_r6a,ours_r7a --base ours_r6a --json "$H/scores_hdtf_test_r7_vs_r6a.json" > "$H/hdtf_test_r7_vs_r6a.txt" 2>&1
  chmod a-w "$H"/scores_hdtf_test*.json; say HDTFDONE
fi
# ---- third studio set
until grep -q STUDIODONE $M/studio_chain.log 2>/dev/null; do sleep 120; done
if ls $M/scores_final3*.json >/dev/null 2>&1; then say "studio set already scored: skipped"; else
  P=$(cat $M/final3_out/people.txt); say "studio set: $(echo $P | wc -w) people"
  G=$(gpu); for s in $P; do CUDA_VISIBLE_DEVICES=$G nice -n 10 $SF -I $M/render.py $F3/$s --calib photo --models "" --refiner ours_r7a=$RUN/best.pt:sparse:anchor > $M/final3_out/${s}_r7.out 2>&1 || say "R7 RENDER FAIL $s"; done
  DD=$(for s in $P; do echo $F3/$s/; done); ARMS=semface,ours_realft3,ours_r6a,ours_r7a
  nice -n 10 $PY -I $M/score.py $DD --align geo --size 512 --arms $ARMS --json $M/scores_final3.json > $M/final3_score_raw.log 2>&1 & a=$!
  nice -n 10 $PY -I $M/score_nogrid.py $DD --align geo --size 512 --arms $ARMS --json $M/scores_final3_nogrid.json > $M/final3_score_nogrid.log 2>&1 & b=$!
  wait $a || say "SCORE FAIL raw"; wait $b || say "SCORE FAIL nogrid"; chmod a-w $M/scores_final3*.json
  (cd $M && $PY -I final3_report.py > final3_report.txt 2>&1) || say "REPORT FAIL"; say STUDIO3DONE
fi
say ALLDONE
