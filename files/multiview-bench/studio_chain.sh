#!/bin/bash
# 22 Dec 2026 (FINAL_PROTOCOL.md, "studio data rebuilt"): (1) re-fetch + prep the 31 studio training people; (2) fetch + prepare the third studio test set
# and render GAGAvatar, SemFace, r3, r6 + anchor (track/render only after the HDTF test benches are rendered). GPU 0. Scores nothing.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; A=/home/pasindu/ava256; F=$A/bench_final3; O=$M/final3_out; L="/home/pasindu/Lightweight model/files/multiview-bench/studio_chain.log"
mkdir -p $F $O $A/data $A/data_test $A/realft
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python; R=/home/pasindu/lite_runs/realft
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2
export M A F O L PY SF
say(){ echo "$(date '+%F %T') $*" >> "$L"; }; export -f say
say "START pid $$"
# ---- (1) training people
fetchtr(){ c=$1; s=${c##*--}; for t in 1 2 3; do [ -e $A/data/$c/.ready ] && break; nice $PY -I $A/slim_fetch.py $c --frames 80 --data $A/data > $O/tr_${s}_fetch.out 2>&1 && touch $A/data/$c/.ready; sleep 5; done
  [ -e $A/data/$c/.ready ] && say "fetched train $s" || say "FETCH FAIL train $s"; }; export -f fetchtr
TR=$(grep -v '^#' $A/train_ids.txt | grep -v CPA784)
echo "$TR" | xargs -P 3 -I{} bash -c 'fetchtr {}'
say "train fetched: $(ls -d $A/data/*/.ready | wc -l); disk $(du -sh $A | cut -f1)"
IDS=$(echo "$TR" | awk -F-- '{print $NF}'); L1=$(echo $IDS | tr ' ' '\n' | awk 'NR%2==1' | paste -sd,); L2=$(echo $IDS | tr ' ' '\n' | awk 'NR%2==0' | paste -sd,)
for k in 1 2; do eval "ONLY=\$L$k"; nice -n 10 $SF -I tools/prep_realft.py $A/realft --frames 80 --only $ONLY --track-cache $A/realft/.track_$k.pt > $O/prep_train_$k.log 2>&1 & done; wait
say "TRAINDATA $(ls $A/realft/*/samples.json | wc -l) people, $(cat $A/realft/*/samples.json | grep -c '"key"') samples; disk $(du -sh $A | cut -f1)"
# ---- (2) third test set: fetch + prepare (CPU), then track/render/align (GPU) once the HDTF benches are done
get(){ c=$1; s=${c##*--}; for t in 1 2 3; do [ -e $A/data_test/$c/.fetched ] && break; nice $PY -I $A/slim_fetch.py $c > $O/${s}_fetch.out 2>&1 && touch $A/data_test/$c/.fetched; grep -q "no speech or neutral" $O/${s}_fetch.out && break; done
  [ -e $A/data_test/$c/.fetched ] && { [ -s $F/$s/meta.json ] || nice $PY -I $M/prepare.py $A/data_test/$c $F/$s > $O/${s}_prep.out 2>&1; } && [ -s $F/$s/meta.json ] && touch $O/$s.ready || { touch $O/$s.skip; say "SKIP $s: $(tail -qn1 $O/${s}_fetch.out $O/${s}_prep.out 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; }; }; export -f get
C=$(grep -v '^#' $A/final3_candidates.txt); echo "$C" | xargs -P 3 -I{} bash -c 'get {}' & X=$!
until grep -q BENCHDONE "/home/pasindu/Lightweight model/files/hdtf-bench/bench_chain.log" 2>/dev/null; do sleep 60; done
try(){ tag=$1; shift; for t in 1 2 3; do nice -n 10 "$@" > $O/$tag.out 2>&1 && return 0; say "FAIL $tag try $t: $(grep -oE '[A-Za-z]*Error.*' $O/$tag.out | tail -1 | cut -c1-140)"; sleep 20; done; return 1; }
n=0; for c in $C; do s=${c##*--}; [ $n -ge 20 ] && break; until [ -e $O/$s.ready ] || [ -e $O/$s.skip ]; do sleep 3; done; [ -e $O/$s.skip ] && continue; b=$F/$s
  { [ -s $b/drive.npz ] || try ${s}_track $SF tools/video_to_kp.py --video $b/frontal.avi --track-ref $b/ref.png --out $b/drive.npz --no-smooth; } &&
  try ${s}_render $SF -I $M/render.py $b --calib photo --models gagavatar,semface --refiner ours_realft3=$R/r3/best.pt:sparse --refiner ours_r6a=$R/r6/best.pt:sparse:anchor &&
  try ${s}_align $SF -I $M/realign.py $b && { n=$((n+1)); echo $s >> $O/people.txt; say "ready $n $s $(grep -h 'scale spread' $O/${s}_align.out)"; } || say "GAVE UP $s"; done
wait $X; say "STUDIODONE test people $n; disk $(du -sh $A | cut -f1)"
