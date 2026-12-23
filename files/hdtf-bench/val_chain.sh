#!/bin/bash
# HDTF TEST benches: build, track, render baselines (GAGAvatar, SemFace, r3, r6 + anchor). GPU 0 (GPU 1 taken by another user, 22 Dec). VAL speakers: dry run of the pipeline, then scored (allowed: VAL is for choosing).
cd "/home/pasindu/Lightweight model"; H="/home/pasindu/Lightweight model/files/hdtf-bench"; M=files/multiview-bench; B=/home/pasindu/hdtf_bench_val; L="$H/val_chain.log"
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; R=/home/pasindu/lite_runs/realft
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
say "START pid $$"
(cd "$H" && SET=val nice -n 10 $SF make_bench.py $B > "$H/make_bench_val.log" 2>&1) || { say "BENCH FAIL"; exit 1; }
say "benches built: $(ls $B | wc -l)"
lane(){ for s in $*; do b=$B/$s
  [ -s $b/drive.npz ] || nice -n 10 $SF tools/video_to_kp.py --video $b/clip.mp4 --track-ref video --ref-frame 0 --out $b/drive.npz --no-smooth > $b/track.out 2>&1 || { say "TRACK FAIL $s"; continue; }
  nice -n 10 $SF -I $M/render.py $b --calib photo --models gagavatar,semface --refiner ours_realft3=$R/r3/best.pt:sparse --refiner ours_r6a=$R/r6/best.pt:sparse:anchor > $b/render.out 2>&1 || { say "RENDER FAIL $s"; continue; }
  say "rendered $s"; done; }
S=($(ls $B)); lane ${S[@]:0:2} & lane ${S[@]:2} & wait
say "BENCHDONE $(ls $B/*/renders/v/ours_r6a.avi 2>/dev/null | wc -l) rendered"
nice -n 10 $SF -I "$H/hdtf_score.py" $B/* --arms gagavatar,semface,ours_realft3,ours_r6a --json "$H/val_baseline.json" > "$H/val_baseline.txt" 2>&1 && say VALSCORED || say "VAL SCORE FAIL"
