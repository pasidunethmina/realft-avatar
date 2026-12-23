#!/bin/bash
# FINAL_PROTOCOL.md addendum (c), 23 Dec: render r7f (= r7/final.pt, + anchor) on the HDTF test benches and the third studio set; score ONCE.
cd "/home/pasindu/Lightweight model"; H="/home/pasindu/Lightweight model/files/hdtf-bench"; M=files/multiview-bench; L="$H/r7f_chain.log"
B=/home/pasindu/hdtf_bench; F3=/home/pasindu/ava256/bench_final3; CK=/home/pasindu/lite_runs/realft/r7/final.pt
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
say "START pid $$ ckpt sha1 $(sha1sum $CK | cut -c1-12)"
if [ -e "$H/scores_hdtf_test_r7f.json" ]; then say "HDTF r7f already scored: skipped"; else
  for b in $B/*/; do nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r7f=$CK:sparse:anchor > $b/render_r7f.out 2>&1 || say "RENDER FAIL $b"; done
  say "HDTF rendered: $(ls $B/*/renders/v/ours_r7f.avi 2>/dev/null | wc -l)"
  nice -n 10 $SF -I "$H/hdtf_score.py" $B/* --arms gagavatar,semface,ours_realft3,ours_r6a,ours_r7f --json "$H/scores_hdtf_test_r7f.json" > "$H/hdtf_test_r7f_report.txt" 2>&1 || say "HDTF SCORE FAIL"
  nice -n 10 $SF -I "$H/hdtf_score.py" $B/* --arms ours_r6a,ours_r7f --base ours_r6a --json "$H/scores_hdtf_test_r7f_vs_r6a.json" > "$H/hdtf_test_r7f_vs_r6a.txt" 2>&1
  chmod a-w "$H"/scores_hdtf_test_r7f*.json; say HDTFDONE
fi
if ls $M/scores_final3_r7f*.json >/dev/null 2>&1; then say "studio r7f already scored: skipped"; else
  P=$(cat $M/final3_out/people.txt)
  for s in $P; do nice -n 10 $SF -I $M/render.py $F3/$s --calib photo --models "" --refiner ours_r7f=$CK:sparse:anchor > $M/final3_out/${s}_r7f.out 2>&1 || say "RENDER FAIL $s"; done
  say "studio rendered"
  DD=$(for s in $P; do echo $F3/$s/; done); ARMS=semface,ours_r6a,ours_r7f
  nice -n 10 $PY -I $M/score.py $DD --align geo --size 512 --arms $ARMS --json $M/scores_final3_r7f.json > $M/final3_r7f_score_raw.log 2>&1 & a=$!
  nice -n 10 $PY -I $M/score_nogrid.py $DD --align geo --size 512 --arms $ARMS --json $M/scores_final3_r7f_nogrid.json > $M/final3_r7f_score_nogrid.log 2>&1 & b=$!
  wait $a || say "SCORE FAIL raw"; wait $b || say "SCORE FAIL nogrid"; chmod a-w $M/scores_final3_r7f*.json
  (cd $M && $PY -I final3_r7f_report.py > final3_r7f_report.txt 2>&1) || say "REPORT FAIL"; say STUDIO3DONE
fi
say ALLDONE
