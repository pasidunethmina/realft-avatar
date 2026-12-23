#!/bin/bash
# Second final set: fetch + prepare (4 at a time), then track, render baselines, align (one GPU lane, GPU 1). Does NOT score.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; A=/home/pasindu/ava256; F=$A/bench_final2; O=$M/final2_out; L=$M/final2_prepare.log; mkdir -p $F $O
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python; R3=/home/pasindu/lite_runs/realft/r3/best.pt
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2
export M A F O L PY
say(){ echo "$(date '+%F %T') $*" >> $L; }; export -f say
get(){ c=$1; s=${c##*--}; for t in 1 2 3; do [ -e $A/data_test/$c/.fetched ] && break; nice $PY -I $A/slim_fetch.py $c > $O/${s}_fetch.out 2>&1 && touch $A/data_test/$c/.fetched; grep -q "no speech or neutral" $O/${s}_fetch.out && break; done
  [ -e $A/data_test/$c/.fetched ] && { [ -s $F/$s/meta.json ] || nice $PY -I $M/prepare.py $A/data_test/$c $F/$s > $O/${s}_prep.out 2>&1; } && [ -s $F/$s/meta.json ] && touch $O/$s.ready || { touch $O/$s.skip; say "SKIP $s: $(tail -qn1 $O/${s}_fetch.out $O/${s}_prep.out 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; }; }; export -f get
say "START pid $$"; C=$(grep -v '^#' $A/final2_candidates.txt); echo "$C" | xargs -P 4 -I{} bash -c 'get {}' & X=$!
try(){ tag=$1; shift; for t in 1 2 3; do nice -n 10 "$@" > $O/$tag.out 2>&1 && return 0; say "FAIL $tag try $t: $(grep -oE '[A-Za-z]*Error.*' $O/$tag.out | tail -1 | cut -c1-140)"; sleep 20; done; return 1; }
n=0; for c in $C; do s=${c##*--}; [ $n -ge 20 ] && break; until [ -e $O/$s.ready ] || [ -e $O/$s.skip ]; do sleep 3; done; [ -e $O/$s.skip ] && continue; b=$F/$s
  { [ -s $b/drive.npz ] || try ${s}_track $SF tools/video_to_kp.py --video $b/frontal.avi --track-ref $b/ref.png --out $b/drive.npz --no-smooth; } &&
  try ${s}_render $SF -I $M/render.py $b --calib photo --models gagavatar,semface --refiner ours_realft3=$R3:sparse && try ${s}_align $SF -I $M/realign.py $b && { n=$((n+1)); echo $s >> $O/people.txt; say "ready $n $s $(grep -h 'scale spread' $O/${s}_align.out)"; } || say "GAVE UP $s"; done
wait $X; say "PREPAREDONE $n"
