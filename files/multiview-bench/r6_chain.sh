#!/bin/bash
# r6_chain.sh <name> <held-out people or ""> : train with studio colour removed, then the checks in FINAL_PROTOCOL.md. GPU 1 only.
N=$1; HOLD=$2; cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; AVA=/home/pasindu/ava256; L=$M/${N}_chain.log; R=/home/pasindu/lite_runs/realft; RUN=$R/$N; VC=$AVA/video_check_calib
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENCV_FOR_THREADS_NUM=2
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python
say(){ echo "$(date '+%F %T') $*" >> $L; }
say "START pid $$"; if grep -q "TRAIN DONE" $RUN.log 2>/dev/null; then say "already trained, checks only"; else [ -e $RUN ] && { say "STOP: $RUN exists"; exit 1; }
nice -n 10 $SF -I tools/train_realft.py --data $AVA/realft --init /home/pasindu/lite_runs/splat_refiner/sparse50k_b5/student.pt --run-dir $RUN --steps 12000 --batch 4 --val-every 1000 \
  --teacher-res 512 --exclude "$HOLD" --antialias --w-hf 2 --match-colour --w-glow 2 --w-tint 1 --keep-all > $RUN.log 2>&1 || { say "STOP: training failed: $(grep Error $RUN.log | tail -1)"; exit 1; }
say "trained: $(tail -1 $RUN.log)"; fi
lane(){ for s in $*; do nice -n 10 $SF -I $M/render.py $AVA/bench_calib/p0/$s --calib photo --models "" --refiner ours_$N=$RUN/best.pt:sparse > $M/${N}_render_$s.log 2>&1 || { say "RENDER FAIL $s"; return 1; }; done; }
lane BPM833 BUS250 CMZ386 & a=$!; lane CVR434 CYQ521 DAT749 & b=$!; wait $a; x=$?; wait $b; y=$?; [ $x$y = 00 ] || exit 1; say rendered
for v in my_video matric_comparison; do nice -n 10 $SF -I $M/render.py $VC/$v --calib photo --models "" --refiner ours_$N=$RUN/best.pt:sparse > $M/${N}_video_$v.log 2>&1 || { say "VIDEO RENDER FAIL $v"; exit 1; }; done
p=(); T=$(mktemp -d); export OMP_NUM_THREADS=2
for v in my_video matric_comparison; do
  nice -n 10 $SF -I $M/video_check.py $VC/$v $v.mp4 > $M/${N}_videocheck_$v.txt 2>&1 & p+=($!)
  nice -n 10 $PY -I $M/tint.py $VC/$v $T/$v > $M/${N}_tint_$v.txt 2>&1 & p+=($!); done
{ echo "# 6 benches"; $PY -I $M/pattern.py gagavatar,ours_$N $AVA/bench_calib/p0/*/ && for v in my_video matric_comparison; do echo "# $v"; $PY -I $M/pattern.py gagavatar,ours_$N $VC/$v || exit 1; done; } > $M/${N}_pattern.txt 2>&1 & p+=($!)
if [ -n "$HOLD" ]; then
  nice -n 10 $PY -I $M/score_notint.py $AVA/bench_calib/p0/*/ --align geo --size 512 --arms ours_$N --json $M/scores_notint_$N.json > $M/notint_$N.log 2>&1 & p+=($!)
  nice -n 10 $PY -I $M/score.py $AVA/bench_calib/p0/*/ --align geo --size 512 --arms ours_$N --json $M/scores_$N.json > $M/${N}_score.log 2>&1 & p+=($!); fi
bad=0; for q in ${p[@]}; do wait $q || bad=1; done; rm -rf "$T"; [ $bad = 0 ] && say ALLDONE || { say "CHECK FAIL"; exit 1; }
