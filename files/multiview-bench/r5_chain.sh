#!/bin/bash
# r5: r5h's recipe on all 29 training people, then the gates in FINAL_PROTOCOL.md. GPU 1 only.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; AVA=/home/pasindu/ava256; L=$M/r5_chain.log; R=/home/pasindu/lite_runs/realft; RUN=$R/r5; VC=$AVA/video_check_calib
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENCV_FOR_THREADS_NUM=2
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python
say(){ echo "$(date '+%F %T') $*" >> $L; }
say "START pid $$"; [ -e $RUN ] && { say "STOP: $RUN exists"; exit 1; }
nice -n 10 $SF -I tools/train_realft.py --data $AVA/realft --init /home/pasindu/lite_runs/splat_refiner/sparse50k_b5/student.pt --run-dir $RUN \
  --steps 12000 --batch 4 --val-every 1000 --teacher-res 512 --antialias --w-hf 2 --keep-all > $RUN.log 2>&1 || { say "STOP: training failed: $(grep Error $RUN.log | tail -1)"; exit 1; }
say "trained: $(tail -1 $RUN.log)"
lane(){ for s in $*; do nice -n 10 $SF -I $M/render.py $AVA/bench_calib/p0/$s --calib photo --models "" --refiner ours_r5=$RUN/best.pt:sparse > $M/r5_render_$s.log 2>&1 || { say "RENDER FAIL $s"; return 1; }; done; }
lane BPM833 BUS250 CMZ386 & a=$!; lane CVR434 CYQ521 DAT749 & b=$!; wait $a; x=$?; wait $b; y=$?; [ $x$y = 00 ] || exit 1; say rendered
# r3 under the same low-passed validation
nice -n 10 $SF -I tools/train_realft.py --data $AVA/realft --init $R/r3/best.pt --run-dir $R/r3_revalidated --steps 1 --batch 4 --teacher-res 512 --antialias --w-hf 2 > $R/r3_revalidated.log 2>&1 & a=$!
( for v in my_video matric_comparison; do
  nice -n 10 $SF -I $M/render.py $VC/$v --calib photo --models "" --refiner ours_r5=$RUN/best.pt:sparse > $M/r5_video_$v.log 2>&1 && nice -n 10 $SF -I $M/video_check.py $VC/$v $v.mp4 > $M/r5_videocheck_$v.txt 2>&1 || exit 1; done ) & b=$!
wait $a; x=$?; wait $b; y=$?; [ $x$y = 00 ] || { say "CHECK FAIL r3val=$x video=$y"; exit 1; }
A=gagavatar,semface,ours_r3h,ours_r5h,ours_r5; B=gagavatar,semface,ours_realft3,ours_r5h,ours_r5
{ echo "# 6 benches"; $PY -I $M/pattern.py $A $AVA/bench_calib/p0/*/; for v in my_video matric_comparison; do echo "# $v"; $PY -I $M/pattern.py $B $VC/$v; done; } > $M/r5_pattern.txt 2>&1 || { say "PATTERN FAIL"; exit 1; }
say ALLDONE
