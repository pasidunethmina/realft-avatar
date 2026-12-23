#!/bin/bash
# r5h: r3h's recipe with the checkerboard blocked in training (FINAL_PROTOCOL.md, 20 Dec 2026). GPU 1 only.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; AVA=/home/pasindu/ava256; L=$M/r5h_chain.log; RUN=/home/pasindu/lite_runs/realft/r5h
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENCV_FOR_THREADS_NUM=2
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python; HOLD=BPM833,BUS250,CMZ386,CVR434,CYQ521,DAT749
say(){ echo "$(date '+%F %T') $*" >> $L; }
say "START pid $$"; [ -e $RUN ] && { say "STOP: $RUN exists"; exit 1; }
nice -n 10 $SF -I tools/train_realft.py --data $AVA/realft --init /home/pasindu/lite_runs/splat_refiner/sparse50k_b5/student.pt --run-dir $RUN \
  --steps 12000 --batch 4 --val-every 1000 --teacher-res 512 --exclude $HOLD --antialias --w-hf 2 --keep-all > $RUN.log 2>&1 || { say "STOP: training failed: $(grep -E 'Error' $RUN.log | tail -1)"; exit 1; }
say "trained: $(tail -1 $RUN.log)"
lane(){ for s in $*; do nice -n 10 $SF -I $M/render.py $AVA/bench_calib/p0/$s --calib photo --models "" --refiner ours_r5h=$RUN/best.pt:sparse > $M/r5h_render_$s.log 2>&1 || { say "RENDER FAIL $s"; return 1; }; done; }
lane BPM833 BUS250 CMZ386 & a=$!; lane CVR434 CYQ521 DAT749 & b=$!; wait $a || exit 1; wait $b || exit 1; say rendered
export OMP_NUM_THREADS=2; cd $M
$PY -I score.py $AVA/bench_calib/p0/*/ --align geo --size 512 --arms ours_r5h --json scores_r5h.json > r5h_score.log 2>&1 & a=$!
$PY -I score_nogrid.py $AVA/bench_calib/p0/*/ --align geo --size 512 --arms ours_r5h --json scores_r5h_nogrid.json > r5h_score_nogrid.log 2>&1 & b=$!
wait $a || { say "SCORE FAIL"; exit 1; }; wait $b || { say "SCORE FAIL nogrid"; exit 1; }
$PY -I r5h_report.py > r5h_report.txt 2>&1 || { say "REPORT FAIL"; exit 1; }
say "ALLDONE $(grep RULE r5h_report.txt | tr '\n' ' ')"
