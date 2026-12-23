#!/bin/bash
# ONE-TIME scoring of the second final set (FINAL_PROTOCOL.md, 21 Dec 2026). Refuses to run twice. GPU 1.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; A=/home/pasindu/ava256; F=$A/bench_final2; L=$M/final2_score.log; R6=/home/pasindu/lite_runs/realft/r6/best.pt
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OPENCV_FOR_THREADS_NUM=2 OMP_NUM_THREADS=2
say(){ echo "$(date '+%F %T') $*" >> $L; }
ls $M/scores_final2*.json >/dev/null 2>&1 && { say "ALREADY SCORED: stopping"; exit 1; }
until grep -qE "TRAINED|STOP" $M/r6_chain.log; do sleep 30; done; grep -q TRAINED $M/r6_chain.log || { say "r6 did not train"; exit 1; }
P=$(cat $M/final2_out/people20.txt); [ $(echo $P | wc -w) = 20 ] || { say "not 20 people"; exit 1; }
say "START pid $$, r6 frozen: $(sha1sum $R6 | cut -c1-12)"
lane(){ for s in $*; do nice -n 10 $SF -I $M/render.py $F/$s --calib photo --models "" --refiner ours_r6=$R6:sparse --refiner ours_r6a=$R6:sparse:anchor > $M/final2_out/${s}_r6.out 2>&1 || { say "RENDER FAIL $s"; return 1; }; done; }
set -- $P; lane ${@:1:7} & a=$!; lane ${@:8:7} & b=$!; lane ${@:15:6} & c=$!; wait $a && wait $b && wait $c || exit 1; say "rendered: $(grep -h 'anchor gain' $M/final2_out/*_r6.out | wc -l) anchors"
D=$(for s in $P; do echo $F/$s/; done); ARMS=semface,ours_realft3,ours_r6,ours_r6a
nice -n 10 $PY -I $M/score.py $D --align geo --size 512 --arms $ARMS --json $M/scores_final2.json > $M/final2_score_raw.log 2>&1 & a=$!
nice -n 10 $PY -I $M/score_nogrid.py $D --align geo --size 512 --arms $ARMS --json $M/scores_final2_nogrid.json > $M/final2_score_nogrid.log 2>&1 & b=$!
nice -n 10 $PY -I $M/score_notint.py $D --align geo --size 512 --arms ours_realft3,ours_r6a --json $M/scores_final2_notint.json > $M/final2_score_notint.log 2>&1 & c=$!
wait $a || say "SCORE FAIL raw"; wait $b || say "SCORE FAIL nogrid"; wait $c || say "SCORE FAIL notint"
chmod a-w $M/scores_final2*.json; (cd $M && $PY -I final2_report.py > final2_report.txt 2>&1) || say "REPORT FAIL"; say FINAL2DONE
